# Copyright 2023 DeepMind Technologies Limited
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

""" Class for sampling new program skeletons. """
from __future__ import annotations
from abc import ABC, abstractmethod

from tracemalloc import start
from typing import Collection, Sequence, Type
import numpy as np
import time

from methods.RESTART import evaluator
from methods.RESTART import buffer
from methods.RESTART import config as config_lib
from methods.RESTART import profile
import requests
import json
import http.client
import os

import asyncio
from openai import OpenAI, AsyncOpenAI
from huggingface_hub import InferenceClient, AsyncInferenceClient
from multiprocessing import Process, Queue
import asyncio
from typing import Any

from methods.RESTART.concept_buffer import LLMConceptGenerator, ConceptLibrary, EquationConcept



class LLM(ABC):
    def __init__(self, samples_per_prompt: int) -> None:
        self._samples_per_prompt = samples_per_prompt

    def _draw_sample(self, prompt: str) -> str:
        """ Return a predicted continuation of `prompt`."""
        raise NotImplementedError('Must provide a language model.')

    @abstractmethod
    def draw_samples(self, prompt: str) -> Collection[str]:
        """ Return multiple predicted continuations of `prompt`. """
        return [self._draw_sample(prompt) for _ in range(self._samples_per_prompt)]



class Sampler:
    """ Node that samples program skeleton continuations and sends them for analysis. """
    _global_samples_nums: int = 1 

    def __init__(
            self,
            database: buffer.ExperienceBuffer,
            evaluators: Sequence[evaluator.Evaluator],
            samples_per_prompt: int,
            config: config_lib.Config,
            max_sample_nums: int | None = None,
            llm_class: Type[LLM] = LLM,
    ):
        self._samples_per_prompt = samples_per_prompt
        self._database = database
        self._evaluators = evaluators
        self._llm = llm_class(samples_per_prompt)
        self._max_sample_nums = max_sample_nums
        self.config = config
        # Let evaluators inherit the same top-level config directly
        for ev in self._evaluators:
            try:
                setattr(ev, '_top_config', self.config)
            except Exception:
                pass

    def _stop_e2e_workers(self) -> None:
        """Gracefully stop persistent E2E workers associated with all evaluators."""
        for ev in self._evaluators:
            try:
                # Evaluator provides an internal cleanup hook
                ev._stop_e2e_worker()
            except Exception:
                pass

    
    def sample(self, **kwargs):
        """ Continuously gets prompts, samples programs, sends them for analysis. """
        # Async queue for concept post-processing tasks
        #concept_queue: asyncio.Queue = asyncio.Queue(maxsize=100)
        #busy_deadlines: dict[int, float] = {}

        #async def concept_worker():
        #    while True:
        #        try:
        #            item = await concept_queue.get()
        #            if item is None:
        #                break
        #            (evaluator_inst, function_obj, island_id, deadline_ts) = item
        #            # Mark island busy during concept update
        #            try:
        #                self._database.mark_island_busy(island_id)
        #                busy_deadlines[island_id] = deadline_ts
        #            except Exception:
        #                pass
                #     # Trigger only the concept LLM pipeline by reusing the evaluator's shared library
                #     try:
                #         # If evaluator exposes async_update_concepts, call it; else skip
                #         if hasattr(evaluator_inst, 'async_update_concepts'):
                #             await evaluator_inst.async_update_concepts(function_obj, island_id)
                #         elif hasattr(evaluator_inst, 'update_concepts'):
                #             await asyncio.to_thread(evaluator_inst.update_concepts, function_obj, island_id)
                #     finally:
                #         try:
                #             self._database.mark_island_free(island_id)
                #             busy_deadlines.pop(island_id, None)
                #             self._database.notify_concept_update()
                #         except Exception:
                #             pass
                #     concept_queue.task_done()
                # except Exception:
                #     # Ensure worker continues on error
                #     continue

        # async def watchdog_worker():
        #     while True:
        #         await asyncio.sleep(0.2)
        #         now = time.time()
        #         to_release = [isl for isl, ddl in list(busy_deadlines.items()) if now > ddl]
        #         for isl in to_release:
        #             try:
        #                 self._database.mark_island_free(isl)
        #                 busy_deadlines.pop(isl, None)
        #             except Exception:
        #                 pass

        # # Start background concept worker
        loop = asyncio.new_event_loop()
        # asyncio.set_event_loop(loop)
        # worker_task = loop.create_task(concept_worker())
        # watchdog_task = loop.create_task(watchdog_worker())

        while True:
            # stop the search process if hit global max sample nums
            if self._max_sample_nums and self.__class__._global_samples_nums >= self._max_sample_nums:
                print("Break 1")
                # Ensure E2E persistent workers are terminated to release GPU/CPU memory
                self._stop_e2e_workers()
                break

            profiler: profile.Profiler = kwargs.get('profiler', None)
            if profiler:
                if profiler._cur_best_program_score == 0:
                    print("Break 2")
                    # Ensure E2E persistent workers are terminated to release GPU/CPU memory
                    self._stop_e2e_workers()
                    break
            
            # Wait until at least one island is free to avoid selecting a busy island
            while not self._database.has_free_island():
                time.sleep(0.05)
            prompt, best_score, baseline_code = self._database.get_prompt()
            
            #reset_time = time.time()
            num_concurent = 20
            #queue = asyncio.Queue(maxsize=self._samples_per_prompt)
            schedule_queue = asyncio.Queue(maxsize=num_concurent)
            # evaluator pool queue: borrow with await get(), return with put_nowait()
            evaluator_queue = asyncio.Queue(maxsize=len(self._evaluators) if self._evaluators is not None else 0)
            for _ev in self._evaluators:
                try:
                    evaluator_queue.put_nowait(_ev)
                except Exception:
                    pass
            
            async def sample_program():
                await schedule_queue.put(1)
                start_time = time.time()
                completion = await self._llm.async_draw_single_sample(prompt.code,self.config)
                sample_time = (time.time() - start_time)
                await schedule_queue.get()
                self._global_sample_nums_plus_one()
                cur_global_sample_nums = self._get_global_sample_nums()
                chosen_evaluator: evaluator.Evaluator = await evaluator_queue.get()
                # Pass additional information to the evaluator
                kwargs['llm_prompt'] = completion.get('full_prompt', '')
                kwargs['llm_response'] = completion.get('response', '')
                try:
                    await asyncio.to_thread(
                        chosen_evaluator.analyse,
                        completion['sample'],
                        prompt.island_id,
                        prompt.version_generated,
                        **kwargs,
                        global_sample_nums=cur_global_sample_nums,
                        sample_time=sample_time,
                        baseline_mse=best_score,
                        baseline_code=baseline_code
                    )
                    # # After analyse, enqueue concept post-processing task
                    # try:
                    #     # Enqueue concept task; pre-mark busy and set watchdog
                    #     self._database.mark_island_busy(prompt.island_id)
                    #     watchdog_seconds = 2 * self.config.evaluate_timeout_seconds
                    #     deadline = time.time() + watchdog_seconds
                    #     await concept_queue.put((chosen_evaluator, None, prompt.island_id, deadline))
                    # except Exception:
                    #     # If enqueue fails, release busy flag immediately
                    #     try:
                    #         self._database.mark_island_free(prompt.island_id)
                    #     except Exception:
                    #         pass
                finally:
                    try:
                        evaluator_queue.put_nowait(chosen_evaluator)
                    except Exception:
                        pass
                #await queue.put(completion)
                
            # async def process_sampled_program():
            #     for count in range(self._samples_per_prompt):
            #         completion_info = await queue.get()

            #         sample_time = (time.time() - reset_time) / (count + 1)

            #         self._global_sample_nums_plus_one()
            #         cur_global_sample_nums = self._get_global_sample_nums()
            #         chosen_evaluator: evaluator.Evaluator = np.random.choice(self._evaluators)
                    
            #         # Pass additional information to the evaluator
            #         kwargs['llm_prompt'] = completion_info.get('full_prompt', '')
            #         kwargs['llm_response'] = completion_info.get('response', '')
                    
            #         chosen_evaluator.analyse(
            #             completion_info['sample'],
            #             prompt.island_id,
            #             prompt.version_generated,
            #             **kwargs,
            #             global_sample_nums=cur_global_sample_nums,
            #             sample_time=sample_time
            #         )
                    
            tasks = [
                loop.create_task(sample_program()) for _ in range(self._samples_per_prompt)
            ] #+ [loop.create_task(process_sampled_program())]
            
            loop.run_until_complete(asyncio.wait(tasks))

            # If all islands are busy, perform bounded wait before continuing to next loop
            if not self._database.has_free_island():
                time.sleep(0.1)

        # # Drain and stop worker on exit
        # try:
        #     loop.run_until_complete(concept_queue.put(None))
        #     loop.run_until_complete(worker_task)
        #     watchdog_task.cancel()
        # except Exception:
        #     pass
        # finally:
        #     loop.close()
        loop.close()

    def _get_global_sample_nums(self) -> int:
        return self.__class__._global_samples_nums

    def set_global_sample_nums(self, num):
        self.__class__._global_samples_nums = num

    def _global_sample_nums_plus_one(self):
        self.__class__._global_samples_nums += 1






def _extract_body(sample: str, config: config_lib.Config) -> str:
    """
    Extract the function body from a response sample, removing any preceding descriptions
    and the function signature. Preserves indentation.
    ------------------------------------------------------------------------------------------------------------------
    Input example:
    ```
    This is a description...
    def function_name(...):
        return ...
    Additional comments...
    ```
    ------------------------------------------------------------------------------------------------------------------
    Output example:
    ```
        return ...
    Additional comments...
    ```
    ------------------------------------------------------------------------------------------------------------------
    If no function definition is found, returns the original sample.
    """
    # Remove thinking process tags first
    #import re
    #sample = re.sub(r'<think>.*?</think>', '', sample, flags=re.DOTALL)
    
    lines = sample.splitlines()
    func_body_lineno = 0
    find_def_declaration = False
    
    for lineno, line in enumerate(lines):
        # find the first 'def' program statement in the response
        if line[:3] == 'def':
            func_body_lineno = lineno
            find_def_declaration = True
            break
    
    if find_def_declaration:
        # for gpt APIs
        if config.use_api:
            code = ''
            for line in lines[func_body_lineno + 1:]:
                code += line + '\n'
        
        # for mixtral
        else:
            code = ''
            indent = '    '
            for line in lines[func_body_lineno + 1:]:
                if line[:4] != indent:
                    line = indent + line
                code += line + '\n'
        
        return code
    
    return sample



class LocalLLM(LLM):
    def __init__(self, 
                 samples_per_prompt: int, 
                 local_llm_url = None,
                 api_url = "https://api.openai.com/v1",
                 api_key = None,
                 batch_inference: bool = True, 
                 trim=True,
                 thinking_enabled=False) -> None:
        """
        Args:
            batch_inference: Use batch inference when sample equation program skeletons. The batch size equals to the samples_per_prompt.
        """
        super().__init__(samples_per_prompt)

        self._api_url = api_url
        self._api_key = api_key
        self._thinking_enabled = thinking_enabled
        print(f"Thinking enabled: {self._thinking_enabled}")
        # port = os.environ.get("LLM_SR_SERVER_PORT", 10001)
        # url = f"http://127.0.0.1:{port}/completions"
        self._local_llm_url = local_llm_url
        instruction_prompt = ("You are a helpful assistant tasked with discovering mathematical function structures for scientific systems. \
                             Complete the 'equation' function below, considering the scientific meaning and relationships of inputs.\n\n")
        self._batch_inference = batch_inference
        # self._url = url
        self._instruction_prompt = instruction_prompt
        self._trim = trim
        #print(self._api_url)
        if "openai" in self._api_url or "localhost" in self._api_url or "dashscope" in self._api_url or "deepseek" in self._api_url:
            print("Using OpenAI API")
            # We will create short-lived clients per request via async context manager to avoid loop-close errors.
        elif "api-inference.huggingface" in self._api_url:
            # client = InferenceClient(
            #     # base_url=self._api_url,
            #     api_key=self._api_key,
            #     headers={"x-use-cache": "false"}
            # )
            self.client = AsyncInferenceClient(
                # base_url=self._api_url,
                api_key=self._api_key,
                headers={"x-use-cache": "false"}
            )


    def draw_samples(self, prompt: str, config: config_lib.Config) -> Collection[str]:
        """Returns multiple equation program skeleton hypotheses for the given `prompt`."""
        if config.use_api:
            return self._draw_samples_api(prompt, config)
        else:
            return self._draw_samples_local(prompt, config)

    async def async_draw_single_sample(self, prompt: str, config: config_lib.Config) -> Collection[str]:
        """Returns multiple equation program skeleton hypotheses for the given `prompt`."""
        if config.use_api:
            return await self._async_draw_single_sample_api(prompt, config)
        else:
            raise ValueError


    def _draw_samples_local(self, prompt: str, config: config_lib.Config) -> Collection[str]:    
        raise NotImplementedError
        # instruction
        prompt = '\n'.join([self._instruction_prompt, prompt])
        while True:
            try:
                all_samples = []
                # response from llm server
                if self._batch_inference:
                    response = self._do_request(prompt)
                    for res in response:
                        all_samples.append(res)
                else:
                    for _ in range(self._samples_per_prompt):
                        response = self._do_request(prompt)
                        all_samples.append(response)

                # trim equation program skeleton body from samples
                if self._trim:
                    all_samples = [_extract_body(sample, config) for sample in all_samples]
                
                return all_samples
            except Exception:
                continue


    def _draw_samples_api(self, prompt: str, config: config_lib.Config) -> Collection[str]:
        prompt = '\n'.join([self._instruction_prompt, prompt])
        messages = [
            {
                "role": "user",
                "content": prompt
            }
        ]

        async def req():
            while True:
                try:
                    async with AsyncOpenAI(base_url=self._api_url, api_key=self._api_key, timeout=3600) as client:
                        completion = await client.chat.completions.create(
                                    model=config.api_model, 
                                    messages=messages, 
                                    max_tokens=30000,
                                    n=self._samples_per_prompt
                                )
                    all_samples = []
                    for choice in completion.choices:
                        response = choice.message.content
                        if self._trim:
                            response = _extract_body(response, config)
                        all_samples.append(response)
                    return all_samples
                except:
                    continue
        
        loop = asyncio.new_event_loop()
        all_samples = loop.run_until_complete(req())
        loop.close()

        # for _ in range(self._samples_per_prompt):
        #     while True:
        #         try:
        #             messages = [
        #                 {
        #                     "role": "user",
        #                     "content": prompt
        #                 }
        #             ]
        #             # conn = http.client.HTTPSConnection(self._api_url)
        #             # payload = json.dumps({
        #             #     "max_tokens": 1024,
        #             #     "model": config.api_model,
        #             #     "messages": messages
        #             # })
        #             # headers = {
        #             #     'Authorization': f"Bearer {self._api_key}",
        #             #     'User-Agent': 'Apifox/1.0.0 (https://apifox.com)',
        #             #     'Content-Type': 'application/json',
        #             #     "x-use-cache": "false"
        #             # }
        #             # conn.request("POST", "/v1/chat/completions", 
        #             #              payload, 
        #             #              headers)
        #             # res = conn.getresponse()
        #             # data = json.loads(res.read().decode("utf-8"))
        #             # response = data['choices'][0]['message']['content']

        #             completion = client.chat.completions.create(
        #                 model=config.api_model, 
        #                 messages=messages, 
        #                 max_tokens=1024
        #             )
        #             response = await completion.choices[0].message.content

        #             if self._trim:
        #                 response = _extract_body(response, config)
                    
        #             all_samples.append(response)
        #             break

        #         except Exception:
        #             continue
        
        return all_samples

    async def _async_draw_single_sample_api(self, prompt: str, config: config_lib.Config, timeout=3600) -> list[dict]:
        original_prompt = prompt  # Store original prompt
        full_prompt = '\n'.join([self._instruction_prompt, prompt])
        messages = [
            {
                "role": "user",
                "content": full_prompt
            }
        ]

        while True:
            try:
                if timeout is None:
                    async with AsyncOpenAI(base_url=self._api_url, api_key=self._api_key, timeout=timeout) as client:
                        completion = await client.chat.completions.create(
                                    model=config.api_model, 
                                    messages=messages, 
                                    max_tokens=30000,
                                    extra_body={"chat_template_kwargs": {"enable_thinking": self._thinking_enabled}}
                                )
                else:
                    async with AsyncOpenAI(base_url=self._api_url, api_key=self._api_key, timeout=None) as client:
                        completion = await client.chat.completions.create(
                                    model=config.api_model, 
                                    messages=messages, 
                                    max_tokens=30000,
                                    timeout=timeout,
                                    extra_body={"chat_template_kwargs": {"enable_thinking": self._thinking_enabled}}
                                )
                
                choice = completion.choices[0]
                raw_response = choice.message.content
                processed_response = _extract_body(raw_response, config) if self._trim else raw_response
                if self._thinking_enabled:
                    if choice.message.reasoning_content:
                        thinking_content = choice.message.reasoning_content
                        raw_response = thinking_content + "\nEND OF THINKING\n" + raw_response
                result = {
                    'sample': processed_response,
                    'prompt': original_prompt,
                    'response': raw_response,
                    'full_prompt': full_prompt
                }
                break
            except:
                continue
        
        return result
    
    
    def _do_request(self, content: str) -> str:
        content = content.strip('\n').strip()
        # repeat the prompt for batch inference
        repeat_prompt: int = self._samples_per_prompt if self._batch_inference else 1
        
        data = {
            'prompt': content,
            'repeat_prompt': repeat_prompt,
            'params': {
                'do_sample': True,
                'temperature': 1.0,
                'top_k': 50,
                'top_p': 1.0,
                'add_special_tokens': False,
                'skip_special_tokens': True,
            }
        }
        
        headers = {'Content-Type': 'application/json'}
        response = requests.post(self._local_llm_url, data=json.dumps(data), headers=headers)
        
        if response.status_code == 200: #Server status code 200 indicates successful HTTP request! 
            response = response.json()["content"]
            
            return response if self._batch_inference else response[0]




# class HuggingfaceLLM(LLM):
#     def __init__(self, 
#                  model="meta-llama/Llama-3.1-8B-Instruct",
#                  samples_per_prompt=4,
#                  trim=True):
#         api_key = os.environ['HF_INF_API_KEY']
#         self.client = InferenceClient(api_key=api_key,
#                                       headers={"x-use-cache": "false"})
#         self.model = model
#         self.samples_per_prompt = samples_per_prompt
#         self._trim = trim

#     def _chat_completion(self, mess_content, **kwargs):
#         messages = [
#             {
#                 "role": "user",
#                 "content": mess_content,
#             },
#         ]
#         completion = self.client.chat.completions.create(
#             model=self.model, 
#             messages=messages, 
#             **kwargs,
#         )
#         return completion.choices[0].message.content
    
#     def draw_samples(self, 
#                      prompt,
#                      config):
#         all_samples = []
#         for _ in range(self.samples_per_prompt):
#             response = self._chat_completion(prompt,
#                                              max_tokens=512,
#                                              temperature=0.8)
                    
#             if self._trim:
#                 response = _extract_body(response, config)
                    
#             all_samples.append(response)
#         return all_samples