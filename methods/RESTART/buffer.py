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
#
# Modifications copyright (C) 2025 Yunlun Li
# ==============================================================================

"""A multi-island experience buffer that implements the evolutionary algorithm."""
from __future__ import annotations

import profile
from collections.abc import Mapping, Sequence
import copy
import dataclasses
import time
from typing import Any, Tuple, Mapping

from absl import logging
import numpy as np
import scipy

from methods.RESTART import code_manipulation
from methods.RESTART import config as config_lib
from methods.RESTART.concept_buffer import ConceptBuffer


Signature = Tuple[float, ...]
ScoresPerTest = Mapping[Any, float]


def _softmax(logits: np.ndarray, temperature: float) -> np.ndarray:
    """Returns the tempered softmax of 1D finite `logits`."""
    if not np.all(np.isfinite(logits)):
        non_finites = set(logits[~np.isfinite(logits)])
        raise ValueError(f'`logits` contains non-finite value(s): {non_finites}')
    if not np.issubdtype(logits.dtype, np.floating):
        logits = np.array(logits, dtype=np.float32)

    result = scipy.special.softmax(logits / temperature, axis=-1)
    index = np.argmax(result)
    result[index] = 1 - np.sum(result[0:index]) - np.sum(result[index + 1:])
    return result


def _reduce_score(scores_per_test: ScoresPerTest) -> float:
    test_scores = [scores_per_test[k] for k in scores_per_test.keys()]
    return sum(test_scores) / len(test_scores)


def _get_signature(scores_per_test: ScoresPerTest) -> Signature:
    """Represents test scores as a canonical signature."""
    return tuple(scores_per_test[k] for k in sorted(scores_per_test.keys()))


@dataclasses.dataclass(frozen=True)
class Prompt:
    """ A prompt produced by the Experience Buffer, to be sent to Samplers.

    Args:
      code: The prompt, ending with the header of the function to be completed.
      version_generated: The function to be completed is `_v{version_generated}`.
      island_id: Identifier of the island that produced the samples
                included in the prompt. Used to direct the newly generated sample
                into the same island.
    """
    code: str
    version_generated: int
    island_id: int


class ExperienceBuffer:
    """A collection of programs, organized as islands."""

    def __init__(
            self,
            config: config_lib.ExperienceBufferConfig,
            template: code_manipulation.Program,
            function_to_evolve: str,
            residual_config: dict | None = None,
    ) -> None:
        self._config: config_lib.ExperienceBufferConfig = config
        self._template: code_manipulation.Program = template
        self._function_to_evolve: str = function_to_evolve
        self._include_params: bool = config.include_params
        # Initialize empty islands.
        self._islands: list[Island] = []
        # Store residual config to decide residual vs boosted prompt wording
        self._residual_config: dict | None = residual_config
        print(f"[ExperienceBuffer] init: num_islands={config.num_islands}")
        for _ in range(config.num_islands):
            self._islands.append(
                Island(template, function_to_evolve, config.functions_per_prompt,
                       config.cluster_sampling_temperature_init,
                       config.cluster_sampling_temperature_period,
                       concept_library_accessor=getattr(self, '_concept_library_accessor', None),
                       num_concepts_in_prompt_header=config.num_concepts_in_prompt_header))
        self._best_score_per_island: list[float] = (
                [-float('inf')] * config.num_islands)
        self._best_program_per_island: list[code_manipulation.Function | None] = (
                [None] * config.num_islands)
        self._best_scores_per_test_per_island: list[ScoresPerTest | None] = (
                [None] * config.num_islands)

        self._last_reset_time: float = time.time()
        # Track islands that are temporarily busy (e.g., awaiting concept updates)
        self._busy_islands: set[int] = set()
        self._concept_update_version: int = 0
        self._concept_library_accessor = None


    def get_prompt(self) -> tuple[Prompt, float, str | None]:
        """Returns a prompt containing samples from one chosen island.

        Prefers non-busy islands if available to avoid selecting islands that
        are pending asynchronous updates (e.g., concept augmentation).
        
        Returns:
            tuple[Prompt, float, str | None]: (prompt, best_score, baseline_code)
        """
        all_ids = list(range(len(self._islands)))
        free_ids = [i for i in all_ids if i not in self._busy_islands]
        if len(free_ids) == 0:
            # All islands are busy; caller may choose to wait and retry.
            # Fall back to random selection to keep backward compatibility,
            # but recommended usage is to check `has_free_island()` before calling.
            island_id = np.random.randint(len(self._islands))
        else:
            island_id = np.random.choice(free_ids)
        code, version_generated, best_score, baseline_code = self._islands[island_id].get_prompt(self._include_params)
        
        return Prompt(code, version_generated, island_id), -best_score, baseline_code


    def _register_program_in_island(
            self,
            program: code_manipulation.Function,
            island_id: int,
            scores_per_test: ScoresPerTest,
            **kwargs 
    ) -> None:
        """Registers `program` in the specified island."""
        self._islands[island_id].register_program(program, scores_per_test)
        score = _reduce_score(scores_per_test)
        if score > self._best_score_per_island[island_id]:
            self._best_program_per_island[island_id] = program
            self._best_scores_per_test_per_island[island_id] = scores_per_test
            self._best_score_per_island[island_id] = score
            logging.info('Best score of island %d increased to %s', island_id, score)

        profiler: profile.Profiler = kwargs.get('profiler', None)
        if profiler:
            global_sample_nums = kwargs.get('global_sample_nums', None)
            sample_time = kwargs.get('sample_time', None)
            evaluate_time = kwargs.get('evaluate_time', None)
            program.score = score
            program.global_sample_nums = global_sample_nums
            program.sample_time = sample_time
            program.evaluate_time = evaluate_time
            profiler.register_function(program)


    def register_program(
            self,
            program: code_manipulation.Function,
            island_id: int | None,
            scores_per_test: ScoresPerTest,
            **kwargs 
    ) -> None:
        """Registers new `program` skeleton hypotheses in the experience buffer."""
        if island_id is None:
            for island_id in range(len(self._islands)):
                self._register_program_in_island(program, island_id, scores_per_test, **kwargs)
        else:
            self._register_program_in_island(program, island_id, scores_per_test, **kwargs)

        # Check island reset
        if time.time() - self._last_reset_time > self._config.reset_period:
            self._last_reset_time = time.time()
            self.reset_islands()

    # ------------------------- Busy Island Management -------------------------
    def mark_island_busy(self, island_id: int) -> None:
        if 0 <= island_id < len(self._islands):
            self._busy_islands.add(island_id)

    def mark_island_free(self, island_id: int) -> None:
        self._busy_islands.discard(island_id)

    def notify_concept_update(self) -> None:
        # Lightweight version bump; can be used for logging or adaptive behavior
        self._concept_update_version += 1

    def has_free_island(self) -> bool:
        all_ids = list(range(len(self._islands)))
        free_ids = [i for i in all_ids if i not in self._busy_islands]
        return len(free_ids) > 0

    def set_concept_library_accessor(self, accessor) -> None:
        """Set the concept library accessor for all islands."""
        self._concept_library_accessor = accessor
        for island in self._islands:
            island._concept_library_accessor = accessor


    def reset_islands(self) -> None:
        """Resets the weaker half of islands."""
        # Sort best scores after adding minor noise to break ties.
        indices_sorted_by_score: np.ndarray = np.argsort(
            self._best_score_per_island +
            np.random.randn(len(self._best_score_per_island)) * 1e-6)
        num_islands_to_reset = self._config.num_islands // 2
        reset_islands_ids = indices_sorted_by_score[:num_islands_to_reset]
        keep_islands_ids = indices_sorted_by_score[num_islands_to_reset:]
        for island_id in reset_islands_ids:
            self._islands[island_id] = Island(
                self._template,
                self._function_to_evolve,
                self._config.functions_per_prompt,
                self._config.cluster_sampling_temperature_init,
                self._config.cluster_sampling_temperature_period,
                concept_library_accessor=self._concept_library_accessor,
                num_concepts_in_prompt_header=self._config.num_concepts_in_prompt_header)
            self._best_score_per_island[island_id] = -float('inf')
            founder_island_id = np.random.choice(keep_islands_ids)
            founder = self._best_program_per_island[founder_island_id]
            founder_scores = self._best_scores_per_test_per_island[founder_island_id]
            self._register_program_in_island(founder, island_id, founder_scores)


class Island:
    """A sub-population of the program skeleton experience buffer."""

    def __init__(
            self,
            template: code_manipulation.Program,
            function_to_evolve: str,
            functions_per_prompt: int,
            cluster_sampling_temperature_init: float,
            cluster_sampling_temperature_period: int,
            concept_library_accessor=None,
            num_concepts_in_prompt_header: int = 5,
    ) -> None:
        self._template: code_manipulation.Program = template
        self._function_to_evolve: str = function_to_evolve
        self._functions_per_prompt: int = functions_per_prompt
        self._cluster_sampling_temperature_init = cluster_sampling_temperature_init
        self._cluster_sampling_temperature_period = (
            cluster_sampling_temperature_period)
        self._concept_library_accessor = concept_library_accessor
        self._num_concepts_in_prompt_header = num_concepts_in_prompt_header
        self._clusters: dict[Signature, Cluster] = {}
        self._num_programs: int = 0


    def register_program(
            self,
            program: code_manipulation.Function,
            scores_per_test: ScoresPerTest,
    ) -> None:
        """Stores a program on this island, in its appropriate cluster."""
        signature = _get_signature(scores_per_test)
        if signature not in self._clusters:
            score = _reduce_score(scores_per_test)
            self._clusters[signature] = Cluster(score, program)
        else:
            self._clusters[signature].register_program(program)
        self._num_programs += 1


    def get_prompt(self, include_params: bool = False) -> tuple[str, int, float, str | None]:
        """Constructs a prompt containing equation program skeletons from this island.
        
        Returns:
            tuple[str, int, float, str | None]: (prompt, version_generated, best_score, baseline_code)
        """
        signatures = list(self._clusters.keys())
        cluster_scores = np.array(
            [self._clusters[signature].score for signature in signatures])
        #print(f"cluster_scores: {cluster_scores}")
        period = self._cluster_sampling_temperature_period
        temperature = self._cluster_sampling_temperature_init * (
                1 - (self._num_programs % period) / period)
        probabilities = _softmax(cluster_scores, temperature)

        functions_per_prompt = min(len(self._clusters), self._functions_per_prompt)

        idx = np.random.choice(
            len(signatures), size=functions_per_prompt, p=probabilities)
        chosen_signatures = [signatures[i] for i in idx]
        implementations = []
        scores = []
        for signature in chosen_signatures:
            cluster = self._clusters[signature]
            implementations.append(cluster.sample_program())
            scores.append(cluster.score)

        indices = np.argsort(scores)
        sorted_implementations = [implementations[i] for i in indices]
        version_generated = len(sorted_implementations) + 1
        
        # Find the best score and corresponding baseline code
        best_score = max(scores) if scores else 0.0
        baseline_code = None
        if sorted_implementations:
            # The last element in sorted_implementations has the highest score
            baseline_program = sorted_implementations[-1]
            baseline_code = str(baseline_program) if baseline_program is not None else None
        return self._generate_prompt(sorted_implementations, include_params), version_generated, best_score, baseline_code


    def _generate_prompt(
            self,
            implementations: Sequence[code_manipulation.Function],
            include_params: bool = False
            ) -> str:
        """ Create a prompt containing a sequence of function `implementations`."""
        implementations = copy.deepcopy(implementations)

        # Format the names and docstrings of functions to be included in the prompt.
        versioned_functions: list[code_manipulation.Function] = []
        for i, implementation in enumerate(implementations):
            new_function_name = f'{self._function_to_evolve}_v{i}'
            implementation.name = new_function_name
            # Update the docstring for all subsequent functions after `_v0`.
            if i >= 1:
                implementation.docstring = f'Improved version of `{self._function_to_evolve}_v{i - 1}`.'
            else:
                implementation.docstring = ''
            # Add residual analysis information if available
            if hasattr(implementation, 'residual_analysis') and implementation.residual_analysis is not None:
                residual_info = implementation.residual_analysis
                optmized_params = implementation.params
                if include_params:
                    param_str = ""
                    for i, param in enumerate(optmized_params):
                        param_str += f"params[{i}] = {param:.6f}, "
                    implementation.docstring += f'\n\n    The optimized parameters are: {param_str}, please check if the parameters are needed and scientific reasonable.\n'
                
                if implementation.score is None:
                    implementation.docstring += f'\n\n    Note: The function is invalid.'
                elif 'residual_function' in residual_info and residual_info['residual_function'] is not None:
                    residual_eq = residual_info['residual_function']
                    residual_mse = residual_info.get('residual_function_MSE_loss', 'N/A')
                    score = getattr(implementation, 'score', 'N/A')
                    MSE = -1.0 * score
                    residual_spec = (
                        f'    Analysis for current equation(f): \n'
                        f'        Given (X,y), Current equation(f) has MSE: {MSE:.6f}, \n'
                        f'        Definitions: current_pred = f_current(X) (the output of current equation).\n'
                        f'        We fit a boosted equation g(X, current_pred) to approximate y.\n'
                        f'        The learned boosted equation candidate is: {residual_eq}, \n'
                        f'        with MSE: {residual_mse:.6f}'
                    )
                    implementation.docstring += f'\n\n{residual_spec}'
                    
            # If the function is recursive, replace calls to itself with its new name.
            implementation = code_manipulation.rename_function_calls(
                str(implementation), self._function_to_evolve, new_function_name)

            # Append concept history (if present) to the docstring for context (configurable)
            versioned_functions.append(
                code_manipulation.text_to_function(implementation))

        # Create header of new function to be completed
        next_version = len(implementations)
        #print(f"next_version: {next_version}")
        new_function_name = f'{self._function_to_evolve}_v{next_version}'
        
        # Generate docstring for the new function header
        new_docstring = f'Improved version of `{self._function_to_evolve}_v{next_version - 1}`.'
        # For the new header, select concepts directly from concept library using fit_score weighted random selection
        if self._concept_library_accessor:
            try:
                selected_concepts = self._weighted_random_select_concepts(num_concepts=self._num_concepts_in_prompt_header)
                #print(f"selected_concepts for header: {selected_concepts}")
                if selected_concepts:
                    concept_block = ConceptBuffer.to_docstring_block(
                        selected_concepts,
                        show_confidence=False,
                        show_fit=True,
                    )
                    if concept_block:
                        # Ensure proper indentation for concept block to match residual analysis
                        new_docstring += f"\n{concept_block}"
            except Exception as e:
                print(f"Error in _generate_prompt for new header concept: {e}")

        # Add residual/boosted guidance only if ANY previous implementation has a residual function
        #print(f"implementations: {implementations}")
        any_has_residual = False
        for _impl in implementations:
            if hasattr(_impl, 'residual_analysis') and _impl.residual_analysis is not None:
                try:
                    _info = _impl.residual_analysis
                    if isinstance(_info, dict) and _info.get('residual_function') is not None:
                        any_has_residual = True
                        break
                except Exception:
                    pass
        print(f"any_has_residual: {any_has_residual}")
        if any_has_residual:
            new_docstring += (
                "\n\n    Consider previous versions of the equation with the corresponding boosted function and concepts(if any) for the problem,\n"
                + '        and create a new version of the equation that is more accurate.\n '
                + '        You can also combine terms from both the equation and boosted function from previous versions\n'
            )
        else:
            new_docstring += (
                "\n\n    Consider previous versions of the equation and concepts(if any) for the problem,\n"
            + '        and create a new version of the equation that is more accurate.\n '
            + '        You can also combine terms from both the equation and function from previous versions\n'
            + '        while keeping the equation scientifically meaningful by retaining proper concepts.\n'
        )
        header = dataclasses.replace(
            implementations[-1],
            name=new_function_name,
            body='',
            docstring=new_docstring,
        )
        #print(f"########################template: {self._template}")
        versioned_functions.append(header)

        # Replace functions in the template with the list constructed here.
        prompt = dataclasses.replace(self._template, functions=versioned_functions)
        
        return str(prompt)

    def _weighted_random_select_concepts(self, num_concepts: int = 3):
        """Select concepts from library using fit_score weighted random selection."""
        if not self._concept_library_accessor:
            print(f"No concept library accessor found")
            return []
            
        try:
            # Get current library
            current_library = self._concept_library_accessor()
            
            # Filter concepts that have fit_score
            concepts_with_scores = []
            for item in current_library:
                if isinstance(item, dict) and 'fit_score' in item:
                    fit_score = item.get('fit_score')
                    if fit_score is not None and fit_score > 0:
                        concepts_with_scores.append(item)
            
            if not concepts_with_scores:
                print(f"No concepts with fit_score found")
                return []
            
            # Extract fit scores and normalize them for probability weights
            fit_scores = np.array([item['fit_score'] for item in concepts_with_scores])
            
            # Use softmax to convert scores to probabilities (temperature=1.0)
            probabilities = _softmax(fit_scores, temperature=1.0)
            
            # Weighted random selection without replacement
            num_to_select = min(num_concepts, len(concepts_with_scores))
            selected_indices = np.random.choice(
                len(concepts_with_scores), 
                size=num_to_select, 
                replace=False, 
                p=probabilities
            )
            
            # Convert selected items to EquationConcept objects
            from methods.RESTART.concept_buffer import EquationConcept
            selected_concepts = []
            for idx in selected_indices:
                item = concepts_with_scores[idx]
                #print(f"item: {item}")
                concept = EquationConcept(
                    name=item.get('name', ''),
                    functions=tuple(item.get('functions', [])),
                    fit_score=item.get('fit_score'),
                    metadata={
                        'source': 'library',
                        'definition': item.get('definition', '')
                    }
                )
                selected_concepts.append(concept)
            
            return selected_concepts
            
        except Exception as e:
            print(f"Error in _weighted_random_select_concepts: {e}")
            return []


class Cluster:
    """ A cluster of programs on the same island and with the same Signature. """

    def __init__(self, score: float, implementation: code_manipulation.Function):
        self._score = score
        self._programs: list[code_manipulation.Function] = [implementation]
        self._lengths: list[int] = [len(str(implementation))]

    @property
    def score(self) -> float:
        return self._score

    def register_program(self, program: code_manipulation.Function) -> None:
        """Adds `program` to the cluster."""
        self._programs.append(program)
        self._lengths.append(len(str(program)))

    def sample_program(self) -> code_manipulation.Function:
        """Samples a program, giving higher probability to shorther programs."""
        normalized_lengths = (np.array(self._lengths) - min(self._lengths)) / (
                max(self._lengths) + 1e-6)
        probabilities = _softmax(-normalized_lengths, temperature=1.0)
        return np.random.choice(self._programs, p=probabilities)