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

#Modifications copyright (C) 2025 Yunlun Li
# ==============================================================================

""" Class for evaluating programs proposed by the Sampler."""
from __future__ import annotations

from abc import abstractmethod, ABC
import ast
import time
from collections.abc import Sequence
from functools import reduce
import copy
from typing import Any, Type
import atexit
import profile
import multiprocessing
from multiprocessing import shared_memory
import ctypes
import signal
import sys
import json
import os
import asyncio
import random
import queue as pyqueue
import re
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures

import torch

from methods.RESTART import code_manipulation
from methods.RESTART import buffer
from methods.RESTART import evaluator_accelerate
import symbolicregression
from methods.RESTART.concept_buffer import ConceptBuffer, LLMConceptGenerator, EquationConcept, ConceptLibrary
from absl import logging

# ---------------------- Variable Renaming Utilities ----------------------
def rename_variables_in_equation(equation_str: str, var_names: list[str]) -> str:
    """Rename variables in equation from x_1, x_2, ... to actual variable names
    
    This function works for both KAN and E2E equations that use generic variable names.
    
    Args:
        equation_str: The equation string with generic variable names
        var_names: List of actual variable names to use
        
    Returns:
        The equation string with renamed variables
    """
    if not var_names:
        return equation_str
    
    # Convert equation to string if it's not already
    equation_str = str(equation_str)
    
    # Create mapping from x_i to actual variable names
    # Handle both x_1, x_2, ... and x0, x1, ... formats
    for i, var_name in enumerate(var_names):
        # Replace x_i with actual variable name (1-indexed)
        pattern1 = r'\bx_' + str(i) + r'\b'
        equation_str = re.sub(pattern1, var_name, equation_str)
        
        # Replace xi with actual variable name (0-indexed)
        pattern2 = r'\bx' + str(i) + r'\b'
        equation_str = re.sub(pattern2, var_name, equation_str)
    
    return equation_str

# ---------------------- Shared Concept Library (per-process) ----------------------
_SHARED_CONCEPT_MANAGER: multiprocessing.Manager | None = None
_SHARED_CONCEPT_LIST = None  # type: ignore
_SHARED_CONCEPT_LOCK = None  # type: ignore
_SHARED_CONCEPT_PATH: str | None = None

def _ensure_shared_concept_store(library_path: str | None, initial_items: list[dict] | None) -> tuple:
    """Ensure a Manager-backed shared concept library and lock exist.

    Returns (shared_list, lock, path).
    """
    global _SHARED_CONCEPT_MANAGER, _SHARED_CONCEPT_LIST, _SHARED_CONCEPT_LOCK, _SHARED_CONCEPT_PATH
    if _SHARED_CONCEPT_MANAGER is None:
        _SHARED_CONCEPT_MANAGER = multiprocessing.Manager()
        _SHARED_CONCEPT_LIST = _SHARED_CONCEPT_MANAGER.list()  # proxy list of dicts
        _SHARED_CONCEPT_LOCK = _SHARED_CONCEPT_MANAGER.RLock()
        _SHARED_CONCEPT_PATH = library_path
        # Initialize from file or initial items
        items: list[dict] = []
        if library_path and os.path.exists(library_path):
            try:
                with open(library_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if isinstance(data, list):
                    items = data
            except Exception:
                items = []
        elif initial_items:
            items = list(initial_items)
        for it in items:
            _SHARED_CONCEPT_LIST.append(it)
    else:
        # If a new path is provided later, keep the first one to avoid churn
        if _SHARED_CONCEPT_PATH is None and library_path is not None:
            _SHARED_CONCEPT_PATH = library_path
        # If shared list is empty but we have a path, try loading once
        if library_path and len(_SHARED_CONCEPT_LIST) == 0 and os.path.exists(library_path):
            try:
                with open(library_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                if isinstance(data, list):
                    for it in data:
                        _SHARED_CONCEPT_LIST.append(it)
            except Exception:
                pass
    return _SHARED_CONCEPT_LIST, _SHARED_CONCEPT_LOCK, _SHARED_CONCEPT_PATH


def reset_shared_concept_store() -> None:
    """Reset the per-process shared concept library so the next Evaluator build
    starts from a clean state (or reloads from file/initial items).
    """
    global _SHARED_CONCEPT_MANAGER, _SHARED_CONCEPT_LIST, _SHARED_CONCEPT_LOCK, _SHARED_CONCEPT_PATH
    try:
        if _SHARED_CONCEPT_MANAGER is not None:
            try:
                _SHARED_CONCEPT_MANAGER.shutdown()
            except Exception:
                pass
    finally:
        _SHARED_CONCEPT_MANAGER = None
        _SHARED_CONCEPT_LIST = None
        _SHARED_CONCEPT_LOCK = None
        _SHARED_CONCEPT_PATH = None


def _e2e_worker_main(task_queue: multiprocessing.Queue):
    """Persistent worker process that loads the E2E model once and serves tasks.
    The task payload must be a dict with keys: 'X', 'y', 'reply_queue'.
    """
    try:
        import numpy as _np
        import torch as _torch
        import symbolicregression as _symreg
        # Load model once in the worker process
        _model = _torch.load("e2e.pt")
        _model.cuda()
        _e2e = _symreg.model.SymbolicTransformerRegressor(
            model=_model,
            max_input_points=200,
            n_trees_to_refine=10,
            rescale=True,
        )
    except Exception as e:
        # If model load fails, keep consuming tasks and reply with error
        _e2e = None
        _model = None

    while True:
        task = task_queue.get()
        if task is None:
            break
        reply_queue: multiprocessing.Queue = task.get('reply_queue')
        try:
            if _e2e is None:
                raise RuntimeError("E2E worker not initialized")
            # Attach shared memory for X and y
            X_name, X_shape, X_dtype_str = task['X_shm']
            y_name, y_shape, y_dtype_str = task['y_shm']
            var_names = task.get('var_names', [])  # Get variable names from task
            shm_X = shared_memory.SharedMemory(name=X_name)
            shm_y = shared_memory.SharedMemory(name=y_name)
            X = _np.ndarray(X_shape, dtype=_np.dtype(X_dtype_str), buffer=shm_X.buf)
            y = _np.ndarray(y_shape, dtype=_np.dtype(y_dtype_str), buffer=shm_y.buf)
            # Sample up to 200 points
            if X.shape[0] > 200:
                sample_ind = _np.random.choice(X.shape[0], 200, replace=False)
            else:
                sample_ind = _np.arange(X.shape[0])
            X_sample = X[sample_ind]
            y_sample = y[sample_ind]
            _e2e.fit(X_sample, y_sample)
            residual_pred = _e2e.predict(X)
            replace_ops = {"add": "+", "mul": "*", "sub": "-", "pow": "**", "inv": "1/"}
            residual_equation = _e2e.retrieve_tree(with_infos=True)["relabed_predicted_tree"].infix()
            for op, replace_op in replace_ops.items():
                residual_equation = residual_equation.replace(op, replace_op)
            
            # Rename variables in the equation
            import re
            def rename_vars(equation_str: str, var_names: list[str]) -> str:
                if not var_names:
                    return equation_str
                equation_str = str(equation_str)
                for i, var_name in enumerate(var_names):
                    # Replace x_i with actual variable name (1-indexed)
                    pattern1 = r'\bx_' + str(i + 1) + r'\b'
                    equation_str = re.sub(pattern1, var_name, equation_str)
                    # Replace xi with actual variable name (0-indexed)
                    pattern2 = r'\bx' + str(i) + r'\b'
                    equation_str = re.sub(pattern2, var_name, equation_str)
                return equation_str
            
            residual_equation = rename_vars(residual_equation, var_names)
            
            residual_mse = float(_np.mean((y - residual_pred) ** 2))
            reply_queue.put({
                'ok': True,
                'residual_mse': residual_mse,
                'residual_equation': residual_equation,
            })
        except Exception as e:
            try:
                reply_queue.put({'ok': False, 'error': str(e)})
            except Exception:
                pass
        finally:
            try:
                shm_X.close()
                shm_y.close()
            except Exception:
                pass

def _e2e_child_once(X_shm_desc, Y_shm_desc, var_names, reply_queue: multiprocessing.Queue) -> None:
    """Run a single E2E task in a fresh process and reply via the queue.
    This is the non-persistent variant of the E2E worker.
    """
    try:
        import numpy as _np
        import torch as _torch
        import symbolicregression as _symreg
        from multiprocessing import shared_memory as _shared_memory
        import re

        _model = _torch.load("e2e.pt")
        _model.cuda()
        _e2e = _symreg.model.SymbolicTransformerRegressor(
            model=_model,
            max_input_points=200,
            n_trees_to_refine=10,
            rescale=True,
        )

        # Attach shared memory for inputs
        X_name, X_shape, X_dtype_str = X_shm_desc
        y_name, y_shape, y_dtype_str = Y_shm_desc
        shm_X = _shared_memory.SharedMemory(name=X_name)
        shm_y = _shared_memory.SharedMemory(name=y_name)
        X = _np.ndarray(X_shape, dtype=_np.dtype(X_dtype_str), buffer=shm_X.buf)
        y = _np.ndarray(y_shape, dtype=_np.dtype(y_dtype_str), buffer=shm_y.buf)

        # Sample up to 200 points
        if X.shape[0] > 200:
            sample_ind = _np.random.choice(X.shape[0], 200, replace=False)
        else:
            sample_ind = _np.arange(X.shape[0])
        X_sample = X[sample_ind]
        y_sample = y[sample_ind]

        _e2e.fit(X_sample, y_sample)
        residual_pred = _e2e.predict(X)
        replace_ops = {"add": "+", "mul": "*", "sub": "-", "pow": "**", "inv": "1/"}
        residual_equation = _e2e.retrieve_tree(with_infos=True)["relabed_predicted_tree"].infix()
        for op, replace_op in replace_ops.items():
            residual_equation = residual_equation.replace(op, replace_op)
        
        # Rename variables in the equation
        def rename_vars(equation_str: str, var_names: list[str]) -> str:
            if not var_names:
                return equation_str
            equation_str = str(equation_str)
            for i, var_name in enumerate(var_names):
                # Replace x_i with actual variable name (1-indexed)
                pattern1 = r'\bx_' + str(i) + r'\b'
                equation_str = re.sub(pattern1, var_name, equation_str)
                # Replace xi with actual variable name (0-indexed)
                pattern2 = r'\bx' + str(i) + r'\b'
                equation_str = re.sub(pattern2, var_name, equation_str)
            return equation_str
        
        residual_equation = rename_vars(residual_equation, var_names)
        
        residual_mse = float(_np.mean((y - residual_pred) ** 2))
        reply_queue.put({
            'ok': True,
            'residual_mse': residual_mse,
            'residual_equation': residual_equation,
        })
    except Exception as e:
        try:
            reply_queue.put({'ok': False, 'error': str(e)})
        except Exception:
            pass
    finally:
        try:
            shm_X.close()
            shm_y.close()
        except Exception:
            pass

def _run_e2e_once(X: np.ndarray, y: np.ndarray, var_names: list[str], timeout_seconds: int) -> dict | None:
    """Spawn a short-lived process to run one E2E computation with a timeout.
    Use shared memory to pass X and y to avoid large pickling overheads.
    Randomly sample 2000 datapoints to reduce memory usage and transfer time.
    """
    ctx = multiprocessing.get_context("spawn")
    reply_queue: multiprocessing.Queue = ctx.Queue()
    
    # Randomly sample 2000 datapoints
    max_samples = 2000
    n_samples = min(len(X), max_samples)
    if len(X) > max_samples:
        # Random sampling without replacement
        indices = np.random.choice(len(X), size=max_samples, replace=False)
        X_subset = X[indices]
        y_subset = y[indices]
    else:
        # Use all data if less than 2000 samples
        X_subset = X
        y_subset = y
    
    # Create shared memory for inputs (using subset)
    shm_X = shared_memory.SharedMemory(create=True, size=X_subset.nbytes)
    shm_y = shared_memory.SharedMemory(create=True, size=y_subset.nbytes)
    X_view = np.ndarray(X_subset.shape, dtype=X_subset.dtype, buffer=shm_X.buf)
    X_view[:] = X_subset
    y_view = np.ndarray(y_subset.shape, dtype=y_subset.dtype, buffer=shm_y.buf)
    y_view[:] = y_subset
    X_desc = (shm_X.name, X_subset.shape, str(X_subset.dtype))
    y_desc = (shm_y.name, y_subset.shape, str(y_subset.dtype))

    process = ctx.Process(
        target=_e2e_child_once,
        args=(X_desc, y_desc, var_names, reply_queue),
        daemon=True,
    )
    process.start()
    result: dict | None = None
    try:
        result = reply_queue.get(timeout=timeout_seconds)
    except pyqueue.Empty:
        result = None
    finally:
        if process.is_alive():
            process.terminate()
        process.join(timeout=5)
        try:
            reply_queue.close()
            reply_queue.join_thread()
        except Exception:
            pass
        # Cleanup shared memory
        try:
            shm_X.close(); shm_X.unlink()
        except Exception:
            pass
        try:
            shm_y.close(); shm_y.unlink()
        except Exception:
            pass
    return result


def _residual_equation_mse_child(X_shm_desc, Y_shm_desc, rhs: str, var_names: list[str], reply_queue: multiprocessing.Queue) -> None:
    """Child process: evaluate residual RHS on X and compute MSE vs y.

    X_shm_desc/Y_shm_desc are tuples (name, shape, dtype_str) used to attach
    shared memory. Only numpy ops are allowed. Returns {'ok': True, 'residual_mse': float}
    or {'ok': False, 'error': str} via reply_queue.
    """
    try:
        import numpy as _np
        from multiprocessing import shared_memory as _shared_memory

        X_name, X_shape, X_dtype_str = X_shm_desc
        y_name, y_shape, y_dtype_str = Y_shm_desc
        shm_X = _shared_memory.SharedMemory(name=X_name)
        shm_y = _shared_memory.SharedMemory(name=y_name)
        X = _np.ndarray(X_shape, dtype=_np.dtype(X_dtype_str), buffer=shm_X.buf)
        y = _np.ndarray(y_shape, dtype=_np.dtype(y_dtype_str), buffer=shm_y.buf)

        # Build safe environment
        local_env: dict[str, Any] = {
            'np': _np,
            'sin': _np.sin,
            'cos': _np.cos,
            'tanh': _np.tanh,
            'exp': _np.exp,
            'log': _np.log,
            'sqrt': _np.sqrt,
            'abs': _np.abs,
            'pow': _np.power,
        }
        for fi, name in enumerate(var_names):
            local_env[name] = X[:, fi]
        pred = eval(rhs, {"__builtins__": {}}, local_env)
        pred = _np.asarray(pred, dtype=float)
        if pred.shape != y.shape:
            pred = pred.reshape(y.shape)
        residual_mse = float(_np.mean((y - pred) ** 2))
        reply_queue.put({'ok': True, 'residual_mse': residual_mse})
    except Exception as e:
        try:
            reply_queue.put({'ok': False, 'error': str(e)})
        except Exception:
            pass
    finally:
        try:
            shm_X.close(); shm_y.close()
        except Exception:
            pass


def _run_residual_equation_mse_once(X: np.ndarray, y: np.ndarray, equation_rhs: str, var_names: list[str], timeout_seconds: int) -> dict | None:
    """Spawn a process to compute residual MSE of a provided RHS using shared memory."""
    ctx = multiprocessing.get_context("spawn")
    reply_queue: multiprocessing.Queue = ctx.Queue()
    # Shared memory for inputs
    shm_X = shared_memory.SharedMemory(create=True, size=X.nbytes)
    shm_y = shared_memory.SharedMemory(create=True, size=y.nbytes)
    X_view = np.ndarray(X.shape, dtype=X.dtype, buffer=shm_X.buf)
    X_view[:] = X
    y_view = np.ndarray(y.shape, dtype=y.dtype, buffer=shm_y.buf)
    y_view[:] = y
    X_desc = (shm_X.name, X.shape, str(X.dtype))
    y_desc = (shm_y.name, y.shape, str(y.dtype))

    process = ctx.Process(
        target=_residual_equation_mse_child,
        args=(X_desc, y_desc, equation_rhs, var_names, reply_queue),
        daemon=True,
    )
    process.start()
    result: dict | None = None
    try:
        result = reply_queue.get(timeout=timeout_seconds)
    except pyqueue.Empty:
        result = None
    finally:
        if process.is_alive():
            process.terminate()
        process.join(timeout=5)
        try:
            reply_queue.close(); reply_queue.join_thread()
        except Exception:
            pass
        try:
            shm_X.close(); shm_X.unlink()
        except Exception:
            pass
        try:
            shm_y.close(); shm_y.unlink()
        except Exception:
            pass
    return result
class _FunctionLineVisitor(ast.NodeVisitor):
    """ Visitor that finds the last line number of a function with a given name."""

    def __init__(self, target_function_name: str) -> None:
        self._target_function_name: str = target_function_name
        self._function_end_line: int | None = None

    def visit_FunctionDef(self, node: Any) -> None: 
        """ Collect the end line number of the target function."""
        if node.name == self._target_function_name:
            self._function_end_line = node.end_lineno
        self.generic_visit(node)

    @property
    def function_end_line(self) -> int:
        """ Line number of the final line of function `target_function_name`."""
        assert self._function_end_line is not None 
        return self._function_end_line


def _trim_function_body(generated_code: str) -> str:
    """ Extract the body of the generated function, trimming anything after it.
    Please note that the indentation is REQUIRED !!!
    """
    if not generated_code:
        return ''

    code = f'def fake_function_header():\n{generated_code}'

    tree = None
    while tree is None:
        try:
            tree = ast.parse(code)
        
        except SyntaxError as e:
            if e.lineno is None: # Nothing could be saved when syntaxError
                return ''
            code = '\n'.join(code.splitlines()[:e.lineno - 1])

    if not code:
        return ''

    visitor = _FunctionLineVisitor('fake_function_header')
    visitor.visit(tree)
    body_lines = code.splitlines()[1:visitor.function_end_line]
    return '\n'.join(body_lines) + '\n\n'


def _sample_to_program(
        generated_code: str,
        version_generated: int | None,
        template: code_manipulation.Program,
        function_to_evolve: str,
) -> tuple[code_manipulation.Function, str]:
    """ 
    Return the compiled generated function and the full runnable program.
    This function removes the content after the generated function body.
    """
    body = _trim_function_body(generated_code)
    if version_generated is not None:
        body = code_manipulation.rename_function_calls(
            code=body,
            source_name=f'{function_to_evolve}_v{version_generated}',
            target_name=function_to_evolve
        )

    program = copy.deepcopy(template)
    evolved_function = program.get_function(function_to_evolve)
    evolved_function.body = body
    
    return evolved_function, str(program)


class Sandbox(ABC):
    """ Sandbox for executing generated code. """

    @abstractmethod
    def run(
            self,
            program: str,
            function_to_run: str,
            function_to_evolve: str,
            inputs: Any,  
            test_input: str, 
            timeout_seconds: int,
            **kwargs
    ) -> tuple[Any, bool]:
        """ Return `function_to_run(test_input)` and whether execution succeeded. """
        raise NotImplementedError(
            'Must provide a sandbox for executing untrusted code.')


class LocalSandbox(Sandbox):
    """
    Secure environment for executing and evaluating LLM generated programs.
    Prevents harmful operations, limits resource usage, and enforces timeouts.
    Returns a 'score' for the executed program.
    """

    def __init__(self, verbose=False, numba_accelerate=False):
        """
        Initialize Sandbox.
        
        Args:
        verbose (bool): Enable detailed output.
        numba_accelerate (bool): Use Numba for acceleration of evaluation (limited compatibility). 
        """
        self._verbose = verbose
        self._numba_accelerate = numba_accelerate


    def run(self, program: str, function_to_run: str, function_to_evolve: str, 
        inputs: Any, test_input: str, timeout_seconds: int, get_result_sleep_time=0.1, result_array_shape=None, **kwargs) -> tuple[Any, bool]:
        """
        Execute the given program sample and return its score and success status.
        
        Note: This sandbox is specific to the equation program skeleton discovery problem.
        """

        dataset = inputs[test_input]
        result_queue = multiprocessing.Queue()
        # Only preallocate shared memory for residuals when running evaluation, not for optimize/execute
        if function_to_run == 'evaluate':
            inferred_shape = None
            if isinstance(dataset, dict) and 'outputs' in dataset:
                inferred_shape = dataset['outputs'].shape
            if inferred_shape is not None:
                array_size = reduce(lambda x, y: x * y, inferred_shape, 1)
                shared_array = multiprocessing.RawArray(ctypes.c_double, array_size)
                shared_array_np = np.ndarray(inferred_shape, dtype=np.float64, buffer=shared_array)
        elif function_to_run == 'execute':
            if result_array_shape is not None:
                array_size = reduce(lambda x, y: x * y, result_array_shape, 1)
                shared_array = multiprocessing.RawArray(ctypes.c_double, array_size)
                shared_array_np = np.ndarray(result_array_shape, dtype=np.float64, buffer=shared_array)
        else:
            shared_array_np = None
        process = multiprocessing.Process(
            target=self._compile_and_run_function,
            args=(program, function_to_run, function_to_evolve, dataset, self._numba_accelerate, result_queue, shared_array_np)
        )
        process.start()
        process.join(timeout=timeout_seconds)
        
        # Terminate the worker if it exceeds the timeout.
        if process.is_alive():
            process.terminate()
            process.join()
            results = None, False
        else:
            results = self._get_results(result_queue, sleep_time=get_result_sleep_time)
        
        if shared_array_np is not None:
            # Attach residual from shared memory if results follow the expected dict format
            try:
                if isinstance(results[0], dict):
                    results[0]['pred'] = shared_array_np
                elif results[1] and function_to_run == 'execute':
                    results = np.array(shared_array_np), True
                else:
                    results = None, False
            except Exception as e:
                print(f"Error: {e}")
                results = None, False
                
        # Validate residual magnitude and round stable values.
        if results[0] is not None and isinstance(results[0], dict) and 'residual' in results[0]:
            if results[0]['residual'] is not None:
                abs_residual = np.abs(results[0]['residual'])
                if np.max(abs_residual) > 1e10:
                    results = None, False
                else:
                    results[0]['residual'] = np.round(results[0]['residual'], 5)

        if self._verbose:
            self._print_evaluation_details(program, results, **kwargs)
        
        # Always cleanup the queue resources to avoid fd/leak accumulation
        try:
            result_queue.close()
            result_queue.join_thread()
        except Exception:
            pass

        return results


    def _get_results(self, queue, sleep_time=0.1):
        for _ in range(5):
            if not queue.empty():
                return queue.get_nowait()
            time.sleep(sleep_time)
        return None, False


    def _print_evaluation_details(self, program, results, **kwargs):
        print('================= Evaluated Program =================')
        function = code_manipulation.text_to_program(program).get_function(kwargs.get('func_to_evolve', 'equation'))
        print(f'{str(function).strip()}\n-----------------------------------------------------')
        print(f'Score: {results}\n=====================================================\n\n')


    def _compile_and_run_function(self, program, function_to_run, function_to_evolve, 
                                  dataset, numba_accelerate, result_queue, shared_array_np=None):
        try:
            
            # Decorate the target function with @numba.jit() when enabled.
            if numba_accelerate:
                program = evaluator_accelerate.add_numba_decorator(
                    program=program,
                    function_to_evolve=function_to_evolve
                )
            
            # Execute the program and resolve the target callable.
            all_globals_namespace = {}
            exec(program, all_globals_namespace)
            function_to_run = all_globals_namespace[function_to_run]
            results = function_to_run(dataset)
            if not isinstance(results, (int, float, list, tuple, np.ndarray,dict)):
                result_queue.put((None, False))
                return
            if shared_array_np is not None:
                if isinstance(results, dict):
                    shared_array_np[:] = results['pred'] # Use slice assignment to copy data into shared array
                    results['residual'] = None
                    results['pred'] = None
                elif isinstance(results, list):
                    for i in range(len(results)):
                        shared_array_np[i] = results[i]
                    results = None  
            result_queue.put((results, True))
            
        # Mark execution as failed on any exception.
        except Exception as e:
            print(f"Execution Error: {e}")
            result_queue.put((None, False))



def _calls_ancestor(program: str, function_to_evolve: str) -> bool:
    """ Return whether the generated function is calling an earlier version. """
    for name in code_manipulation.get_functions_called(program):
        if name.startswith(f'{function_to_evolve}_v'):
            return True
    return False



class Evaluator:
    """ Class that analyses functions generated by LLMs. """

    def __init__(
            self,
            database: buffer.ExperienceBuffer,
            template: code_manipulation.Program,
            function_to_evolve: str, 
            function_to_run: str, 
            inputs: Sequence[Any], 
            timeout_seconds: int = 30,
            sandbox_class: Type[Sandbox] = Sandbox,
            residual_config: dict = None,
            concept_llm_cfg: dict = None,
            llm_api_url: str = None,
            llm_api_key: str = None,
            llm_model: str = None,
    ):
        self._database = database
        self._template = template
        self._function_to_evolve = function_to_evolve
        self._function_to_run = function_to_run
        self._inputs = inputs
        self._timeout_seconds = timeout_seconds
        self._sandbox = sandbox_class()
        self._residual_config = residual_config
        # Non-persistent E2E mode: do not start a background worker automatically
        self._e2e_task_queue: multiprocessing.Queue | None = None
        self._e2e_worker: multiprocessing.Process | None = None
        self._e2e_manager: Any | None = None
        # Keep cleanup hook (no-op if nothing started)
        atexit.register(self._stop_e2e_worker)

        # Initialize shared concept library cache (Evaluator-level)
        self.llm_api_url = llm_api_url
        self.llm_api_key = llm_api_key
        self.llm_model = llm_model
        self.concept_llm_cfg = concept_llm_cfg or {}
        library_path = self.concept_llm_cfg.get('library_path')
        initial_items = self.concept_llm_cfg.get('library', [])
        shared_list, shared_lock, shared_path = _ensure_shared_concept_store(library_path, initial_items)
        self._concept_shared_list = shared_list
        self._concept_shared_lock = shared_lock
        self._concept_library_path = shared_path
        
        # Set concept library accessor for the experience buffer
        def concept_library_accessor():
            with self._concept_shared_lock:
                return list(self._concept_shared_list)
        
        self._database.set_concept_library_accessor(concept_library_accessor)
        # basic metrics counters
        self._metrics = {
            'e2e_ok': 0,
            'e2e_fail': 0,
            'residual_child_ok': 0,
            'residual_child_fail': 0,
            'concept_ok': 0,
            'concept_fail': 0,
        }

    def _record_metric(self, name: str, ok: bool) -> None:
        try:
            key = f"{name}_{'ok' if ok else 'fail'}"
            if key in self._metrics:
                self._metrics[key] += 1
            total_key_ok = f"{name}_ok"
            total_key_fail = f"{name}_fail"
            ok_v = self._metrics.get(total_key_ok, 0)
            fail_v = self._metrics.get(total_key_fail, 0)
            total = ok_v + fail_v
            if total > 0 and total % 20 == 0:
                rate = fail_v / max(1, total)
                if rate >= 0.5:
                    logging.warning("High failure rate for %s: %.1f%% (%d/%d)", name, rate*100, fail_v, total)
        except Exception:
            pass

    def _start_e2e_worker(self) -> None:
        if self._e2e_worker is not None and self._e2e_worker.is_alive():
            return
        # Start a Manager for proxy objects (e.g., reply queues)
        ctx = multiprocessing.get_context("spawn")
        if self._e2e_manager is None:
            self._e2e_manager = ctx.Manager()
        self._e2e_task_queue = ctx.Queue()
        self._e2e_worker = ctx.Process(
            target=_e2e_worker_main,
            args=(self._e2e_task_queue,),
            daemon=True,
        )
        self._e2e_worker.start()

    def _stop_e2e_worker(self) -> None:
        try:
            if self._e2e_task_queue is not None:
                self._e2e_task_queue.put(None)
        except Exception:
            pass
        if self._e2e_worker is not None and self._e2e_worker.is_alive():
            self._e2e_worker.terminate()
            self._e2e_worker.join(timeout=5)
        # Close and join the task queue to release resources
        try:
            if self._e2e_task_queue is not None:
                try:
                    self._e2e_task_queue.close()
                except Exception:
                    pass
                try:
                    self._e2e_task_queue.join_thread()
                except Exception:
                    pass
        finally:
            self._e2e_task_queue = None
        self._e2e_worker = None
        # Shutdown Manager if present
        try:
            if self._e2e_manager is not None:
                self._e2e_manager.shutdown()
        except Exception:
            pass
        self._e2e_manager = None

    def _restart_e2e_worker(self) -> None:
        self._stop_e2e_worker()
        self._start_e2e_worker()

    def _run_e2e_persistent(self, X: np.ndarray, y: np.ndarray, var_names: list[str], timeout_seconds: int) -> dict | None:
        """Submit an E2E task to a persistent worker and wait with timeout.

        Lazily starts the worker (spawn mode). Uses a Manager-backed Queue for replies
        to ensure cross-process pickling. On failure, restarts the worker once.
        """
        # Ensure worker is running
        if self._e2e_worker is None or not self._e2e_worker.is_alive() or self._e2e_task_queue is None:
            self._start_e2e_worker()

        # Build reply queue using spawn context queue (lighter than Manager.Queue)
        ctx = multiprocessing.get_context("spawn")
        reply_queue: multiprocessing.Queue = ctx.Queue()
        # Create shared memory for inputs
        shm_X = shared_memory.SharedMemory(create=True, size=X.nbytes)
        shm_y = shared_memory.SharedMemory(create=True, size=y.nbytes)
        X_view = np.ndarray(X.shape, dtype=X.dtype, buffer=shm_X.buf)
        X_view[:] = X
        y_view = np.ndarray(y.shape, dtype=y.dtype, buffer=shm_y.buf)
        y_view[:] = y
        payload = {
            "X_shm": (shm_X.name, X.shape, str(X.dtype)),
            "y_shm": (shm_y.name, y.shape, str(y.dtype)),
            "var_names": var_names,
            "reply_queue": reply_queue,
        }

        # Try submit; if queue broken, restart worker and retry once
        try:
            assert self._e2e_task_queue is not None
            self._e2e_task_queue.put(payload)
        except Exception:
            self._restart_e2e_worker()
            assert self._e2e_task_queue is not None
            self._e2e_task_queue.put(payload)

        # Wait with timeout
        try:
            result = reply_queue.get(timeout=timeout_seconds)
        except pyqueue.Empty:
            result = None
        finally:
            # Cleanup shared memory by owner (parent)
            try:
                shm_X.close(); shm_X.unlink()
            except Exception:
                pass
            try:
                shm_y.close(); shm_y.unlink()
            except Exception:
                pass
            try:
                reply_queue.close()
                reply_queue.join_thread()
            except Exception:
                pass
        return result
    
    def get_variable_names(self, X_shape=None):
        """Get variable names from equation template
 
        Args:
            X_shape: Optional shape tuple for fallback variable naming
             
        Returns:
            list: Variable names
        """
        try:
            function = code_manipulation.text_to_program(str(self._template)).get_function(self._function_to_evolve)
            arglist = function.args
            sig_code = f"def __tmp__({arglist}):\n    pass\n"
            sig_ast = ast.parse(sig_code)
            fn = sig_ast.body[0]
            names = [a.arg for a in fn.args.args]
            names = [n for n in names if n != 'params']
            return names
        except Exception:
            # Use X_shape if provided, otherwise default to 2 variables
            num_vars = X_shape[1] if X_shape else 2
            return [f"x{i}" for i in range(num_vars)]
        
    def analyse(
            self,
            sample: str,
            island_id: int | None,
            version_generated: int | None,
            **kwargs 
    ) -> None:
        """ Compile the hypothesis sample into a program and executes it on test inputs. """
        # Extract prompt and response information from kwargs
        llm_prompt = kwargs.pop('llm_prompt', None)
        llm_response = kwargs.pop('llm_response', None)
        baseline_mse = kwargs.pop('baseline_mse', None)
        baseline_code = kwargs.pop('baseline_code', None)
        min_fit = float(self.concept_llm_cfg.get('min_fit_to_add', 70))
        max_concepts = self.concept_llm_cfg.get('max_concepts')
        new_function, program = _sample_to_program(
            sample, version_generated, self._template, self._function_to_evolve)
        
        
        # Store prompt and response information in the function
        new_function.prompt = llm_prompt
        new_function.response = llm_response
        
        scores_per_test = {}

        time_reset = time.time()
        assert len(self._inputs) == 1, "Only one input is supported"
        for current_input in self._inputs:
            assert current_input == 'data', "Only data input is supported"                
            test_output_dict, runs_ok = self._sandbox.run(
                program, self._function_to_run, self._function_to_evolve, self._inputs, current_input,
                self._timeout_seconds
            )
            if runs_ok and not _calls_ancestor(program, self._function_to_evolve) and test_output_dict is not None:
                if not isinstance(test_output_dict['loss'], (int, float)):
                    print(f'Error: test_output is {test_output_dict}')
                    raise ValueError('@function.run did not return an int/float score.')
                scores_per_test[current_input] = test_output_dict['loss']
                new_function.score = scores_per_test[current_input]
                new_function.params = test_output_dict['optimized_params']
                if self._residual_config is not None:
                    # Common configuration and dataset extraction
                    timeout_seconds = int(self._residual_config.get('e2e_timeout', 120))
                    # Prepare inputs matrix X and targets for both modes
                    inputs_data = self._inputs['data']['inputs']  # List of input arrays
                    X = np.column_stack(inputs_data)  # Shape: (n_samples, n_features)
                    y_outputs = self._inputs['data']['outputs']
                    print(f"using structure analysis mode with {self._residual_config.get('type', 'e2e')}")
                    try:
                        pred = test_output_dict['pred']
                        # In boosted mode, target is the original outputs
                        y = y_outputs
                        # Augment X with model prediction as an extra feature so f(x) becomes part of equation
                        pred_col = np.asarray(pred, dtype=float).reshape(-1, 1)
                        X_boosted = np.concatenate([X, pred_col], axis=1)
                        # Build variable names and append current_pred for the new column
                        var_names = self.get_variable_names(X.shape)
                        var_names = list(var_names) + ['current_pred']
                        
                        # Initialize variables
                        residual_mse, residual_equation = None, None
                        
                        # Apply different methods based on configuration
                        if self._residual_config['type'] == 'e2e':
                            use_persistent = self._residual_config.get('e2e_persistent', False)
                            if use_persistent:
                                result = self._run_e2e_persistent(X_boosted, y, var_names, timeout_seconds)
                                if result is None:
                                    # Fallback to one-off if persistent timed out
                                    result = _run_e2e_once(X_boosted, y, var_names, timeout_seconds)
                            else:
                                # Non-persistent: run E2E once per request with timeout
                                result = _run_e2e_once(X_boosted, y, var_names, timeout_seconds)
                            if result is not None and result.get('ok'):
                                residual_mse = result.get('residual_mse')
                                residual_equation = result['residual_equation']
                                self._record_metric('e2e', True)
                                print(f"E2E processing completed successfully")
                            else:
                                if result is not None:
                                    print(f"E2E processing failed: {result.get('error')}")
                                else:
                                    print(f"E2E processing timed out after {timeout_seconds} seconds")
                                residual_mse, residual_equation = None, None
                                self._record_metric('e2e', False)
                        
                        elif self._residual_config['type'] == 'llm':
                            print(f"LLM-based non-additive residual function discovery")
                            try:
                                def process_with_llm_boosted(X_boosted, y, var_names):
                                    """Process non-additive residual with LLM"""
                                    # Sample points to keep the prompt compact
                                    num_points: int = int(self._residual_config.get('llm_sample_points', 100))
                                    rng = np.random.default_rng()
                                    if X_boosted.shape[0] > num_points:
                                        sample_idx = rng.choice(X_boosted.shape[0], num_points, replace=False)
                                    else:
                                        sample_idx = np.arange(X_boosted.shape[0])
                                    X_sample = X_boosted[sample_idx]
                                    y_sample = y[sample_idx]

                                    # Build prompt for boosted mode (target prediction)
                                    def _build_llm_boosted_prompt(X_mat: np.ndarray, y_vec: np.ndarray, names: list[str]) -> str:
                                        num_features = X_mat.shape[1]
                                        header_cols = names + ["target"]
                                        header = ",".join(header_cols)
                                        rows = []
                                        for i in range(X_mat.shape[0]):
                                            vals = [f"{X_mat[i, j]:.6g}" for j in range(num_features)]
                                            vals.append(f"{y_vec[i]:.6g}")
                                            rows.append(",".join(vals))
                                        csv_block = "\n".join([header] + rows)

                                        allowed_funcs = (
                                            "Allowed operators: +, -, *, /, ** (power).\n"
                                            "Allowed functions: sin, cos, tanh, exp, log, sqrt, abs, pow.\n"
                                        )
                                        feature_list = ", ".join(names)
                                        guidance = (
                                            f"Task: Given the data pairs ({feature_list}, target), infer a concise, closed-form Python expression g({feature_list}) such that target ≈ g({feature_list}).\n"
                                            "Definitions:\n"
                                            "- current_pred: the current model prediction, i.e., current_pred = f_current(X).\n"
                                            "Goal: Learn a boosted equation using current_pred as an extra input so that target ≈ g(X, current_pred).\n"
                                            "Constraints: Do not redefine current_pred or f_current; treat current_pred as a provided input variable. Prefer simple, physically/chemically meaningful forms.\n"
                                            "Output: EXACTLY one line in the format: target = <python expression>\n"
                                            "Syntax: Use Python/numpy math; no code fences, explanations, or extra text.\n"
                                        )

                                        data_section = (
                                            "Data (CSV):\n" + csv_block + "\n\n"
                                        )
                                        return guidance + allowed_funcs + data_section

                                    llm_prompt = _build_llm_boosted_prompt(X_sample, y_sample, var_names)

                                    residual_equation = None
                                    residual_mse = None

                                    # Call OpenAI-compatible chat completion endpoint
                                    try:
                                        from openai import AsyncOpenAI
                                        # Inherit from top-level config
                                        api_url = self.llm_api_url
                                        api_key = self.llm_api_key
                                        model_name = self.llm_model

                                        messages = [{"role": "user", "content": llm_prompt}]

                                        async def _request_once():
                                            async with AsyncOpenAI(base_url=api_url, api_key=api_key, timeout=60) as client:
                                                completion = await client.chat.completions.create(
                                                    model=model_name,
                                                    messages=messages,
                                                    max_tokens=10240,
                                                    temperature=0.7,
                                                    n=1,
                                                    extra_body={"chat_template_kwargs": {"enable_thinking": False}}
                                                )
                                                return completion.choices[0].message.content

                                        import asyncio as _asyncio
                                        loop = _asyncio.new_event_loop()
                                        try:
                                            raw_response = loop.run_until_complete(_request_once())
                                            print(f"LLM-based non-additive residual function discovery completed successfully")
                                            print(f"LLM-based non-additive residual function discovery: {raw_response}")
                                        finally:
                                            try:
                                                loop.close()
                                            except Exception:
                                                pass

                                        # Parse response to extract the formula line
                                        def _extract_boosted_equation(text: str) -> str | None:
                                            if text is None:
                                                return None
                                            cleaned = text.strip()
                                            # Remove backticks/code fences if present
                                            if cleaned.startswith("```"):
                                                cleaned = cleaned.strip("`")
                                            # Take the first non-empty line
                                            first_line = None
                                            for line in cleaned.splitlines():
                                                if line.strip():
                                                    first_line = line.strip()
                                                    break
                                            if first_line is None:
                                                return None
                                            # Ensure we have the form: target = ...
                                            if "=" in first_line:
                                                left, right = first_line.split("=", 1)
                                                if left.strip().lower() == "target":
                                                    eq = right.strip()
                                                else:
                                                    # If user provided something like y = ..., rewrite
                                                    eq = right.strip()
                                            else:
                                                eq = first_line
                                            # Normalize power operator
                                            eq = eq.replace("^", "**")
                                            return f"target = {eq}"

                                        residual_equation = _extract_boosted_equation(raw_response)
                                        print(f"LLM-based non-additive residual function discovery: {residual_equation}")
                                        # Evaluate equation over full X to estimate MSE
                                        def _eval_boosted_equation_on_X(equation: str, X_full: np.ndarray, names: list[str]) -> np.ndarray | None:
                                            try:
                                                if equation is None:
                                                    return None
                                                rhs = equation.split("=", 1)[1].strip()
                                                local_env: dict[str, Any] = {
                                                    'np': np,
                                                    'sin': np.sin,
                                                    'cos': np.cos,
                                                    'tanh': np.tanh,
                                                    'exp': np.exp,
                                                    'log': np.log,
                                                    'sqrt': np.sqrt,
                                                    'abs': np.abs,
                                                    'pow': np.power,
                                                }
                                                for fi, name in enumerate(names):
                                                    local_env[name] = X_full[:, fi]
                                                pred = eval(rhs, {"__builtins__": {}}, local_env)
                                                pred = np.asarray(pred, dtype=float)
                                                if pred.shape != y.shape:
                                                    pred = pred.reshape(y.shape)
                                                print(f"LLM boosted equation evaluation: {pred}")
                                                return pred
                                            except Exception as _e:
                                                print(f"Error in LLM boosted equation evaluation: {_e}")
                                                return None

                                        # Evaluate equation and compute MSE
                                        if residual_equation is not None:
                                            rhs = residual_equation.split("=", 1)[1].strip()
                                            print(f"RHS boosted equation evaluation: {rhs}")
                                            if rhs:
                                                # Compute MSE using the same approach as additive residual
                                                result = _run_residual_equation_mse_once(
                                                    X=X_boosted,
                                                    y=y,
                                                    equation_rhs=rhs,
                                                    var_names=var_names,
                                                    timeout_seconds=timeout_seconds
                                                )
                                                if result is not None and result.get('ok'):
                                                    residual_mse = result.get('residual_mse')
                                                else:
                                                    residual_mse = None
                                                    if result is not None:
                                                        print(f"Error computing LLM boosted equation MSE: {result.get('error')}")
                                                    else:
                                                        print(f"LLM boosted equation MSE computation timed out")
                                            else:
                                                residual_mse = None

                                    except Exception as api_e:
                                        print(f"Error calling LLM API for boosted mode: {api_e}")
                                        residual_equation, residual_mse = None, None

                                    return residual_equation, residual_mse
                                
                                residual_equation, residual_mse = process_with_llm_boosted(X_boosted, y, var_names)
                                if residual_equation is not None and residual_mse is not None:
                                    print(f"LLM-based non-additive residual function discovery completed successfully")
                                    self._record_metric('llm', True)
                                else:
                                    print(f"LLM-based non-additive residual function discovery failed")
                                    self._record_metric('llm', False)
                            except Exception as e:
                                print(f"Error in LLM-based non-additive residual function discovery: {e}")
                                residual_equation, residual_mse = None, None
                                self._record_metric('llm', False)
                        
                        else:
                            print(f"Unknown residual method type: {self._residual_config['type']}, falling back to e2e")
                            # Fallback to e2e method
                            use_persistent = self._residual_config.get('e2e_persistent', False)
                            if use_persistent:
                                result = self._run_e2e_persistent(X_boosted, y, var_names, timeout_seconds)
                                if result is None:
                                    result = _run_e2e_once(X_boosted, y, var_names, timeout_seconds)
                            else:
                                result = _run_e2e_once(X_boosted, y, var_names, timeout_seconds)
                            if result is not None and result.get('ok'):
                                residual_mse = result.get('residual_mse')
                                residual_equation = result['residual_equation']
                                self._record_metric('e2e', True)
                            else:
                                residual_mse, residual_equation = None, None
                                self._record_metric('e2e', False)
                        
                        # Prepare residual analysis result
                        if residual_equation is not None and residual_mse is not None:
                            residual_analysis = {
                                'residual_function': residual_equation,
                                'residual_function_MSE_loss': residual_mse
                            }
                        else:
                            residual_analysis = {
                                'residual_function': None,
                                'residual_function_MSE_loss': None
                            }
                    except Exception as e:
                        print(f"Error in non-additive residual processing: {e}")
                        residual_analysis = {
                            'residual_function': None,
                            'residual_function_MSE_loss': None
                        }
                new_function.residual_analysis = residual_analysis
            else:
                # No residual config provided, set residual_analysis to None
                new_function.residual_analysis = None
            
                # ---------------- Concept extraction (equation + residual) ----------------
            try:
                def _copy_with_source(c: EquationConcept, source: str) -> EquationConcept:
                    # Merge existing metadata with source information
                    merged_metadata = (c.metadata or {}).copy()
                    merged_metadata["source"] = source
                    return EquationConcept(
                        name=c.name,
                        functions=c.functions,
                        count=c.count,
                        confidence=c.confidence,
                        fit_score=c.fit_score,
                        metadata=merged_metadata,
                    )

                # Skip base concept detection - rely on LLM-generated concepts only
                eq_concepts: list[EquationConcept] = []
                res_concepts: list[EquationConcept] = []

                # 3) Library selection + optional new concept + fit scoring (LLM)
                hl_concepts: list[EquationConcept] = []
                try:
                    # Inherit concept_llm from top-level config only
                    if self.concept_llm_cfg and self.concept_llm_cfg.get('enable', False):
                        print(f'concept llm enabled')
                        api_url = self.llm_api_url
                        api_key = self.llm_api_key
                        model_name = self.llm_model
                        # Combine equation/residual snippets into one code block + metrics for richer HL concepts
                        eq_code = new_function.body
                        res_equation_str = None
                        if isinstance(new_function.residual_analysis, dict):
                            res_equation_str = new_function.residual_analysis.get('residual_function')
                        try:
                            eq_loss_val = float(new_function.score) if new_function.score is not None else None
                            if isinstance(eq_loss_val, (int, float)):
                                eq_loss_val = -eq_loss_val
                        except Exception as e:
                            print(f"Error in equation loss value: {e}")
                            eq_loss_val = None
                        try:
                            res_loss_val = None
                            if isinstance(new_function.residual_analysis, dict):
                                res_loss_val = new_function.residual_analysis.get('residual_function_MSE_loss')
                        except Exception as e:
                            print(f"Error in residual loss value: {e}")
                            res_loss_val = None
                        
                        metrics_block = ""
                        if eq_loss_val is not None or res_loss_val is not None:
                            metrics_block = "# Metrics:\n"
                            if eq_loss_val is not None:
                                metrics_block += f"Current equation MSE loss: {eq_loss_val}\n"
                            if res_loss_val is not None:
                                metrics_block += f"Boosted MSE loss: {res_loss_val}\n"
                        combined_code = f"# Current Equation:\n{eq_code}\n\n" + metrics_block
                        if res_equation_str:
                            combined_code += f"\n# Boosted equation:\n{res_equation_str}\n"
                        def _llm_call(prompt: str) -> str:
                            from openai import OpenAI
                            client = OpenAI(base_url=api_url, api_key=api_key,timeout=60)
                            resp = client.chat.completions.create(
                                model=model_name,
                                messages=[{"role": "user", "content": prompt}],
                                max_tokens=5096,
                                temperature=0.7,
                                n=1,
                                extra_body={"chat_template_kwargs": {"enable_thinking": False}}
                            )
                            return resp.choices[0].message.content or ""

                        current_mse = -new_function.score if hasattr(new_function, 'score') and new_function.score is not None else float('inf')

                        def calculate_fit_score(current_mse, baseline_mse):
                            """Calculate fit score based on MSE improvement over baseline."""
                            if baseline_mse is None or current_mse is None:
                                return 0.0
                            if current_mse >= baseline_mse:
                                return 0.0

                            improvement_ratio = (baseline_mse - current_mse) / baseline_mse
                            absolute_improvement = baseline_mse - current_mse

                            import math
                            min_score = 0.0
                            max_score = 100.0
                            relative_score = 1 - math.exp(-2.0 * improvement_ratio)
                            absolute_score = 1 - math.exp(-math.log(1 + absolute_improvement))
                            log_abs_improvement = math.log10(max(absolute_improvement, 1e-10))

                            default_weight_absolute = [0.7, 0.5, 0.2, 0.0]
                            default_weight_relative = [0.3, 0.5, 0.8, 1.0]
                            cfg_weight_absolute = self.concept_llm_cfg.get('weight_absolute', default_weight_absolute) if self.concept_llm_cfg else default_weight_absolute
                            cfg_weight_relative = self.concept_llm_cfg.get('weight_relative', default_weight_relative) if self.concept_llm_cfg else default_weight_relative

                            if self.concept_llm_cfg.get('weight_absolute', None) is not None:
                                print(f"########################cfg_weight_absolute: {cfg_weight_absolute}")
                            if self.concept_llm_cfg.get('weight_relative', None) is not None:
                                print(f"########################cfg_weight_relative: {cfg_weight_relative}")

                            def _coerce_weights_list(value, default):
                                try:
                                    if isinstance(value, (list, tuple)) and len(value) == 4:
                                        return [float(v) for v in value]
                                except Exception:
                                    raise ValueError(f"Invalid weight list: {value}")
                                return default

                            weight_absolute = _coerce_weights_list(cfg_weight_absolute, default_weight_absolute)
                            weight_relative = _coerce_weights_list(cfg_weight_relative, default_weight_relative)

                            if log_abs_improvement >= 1:
                                idx = 0
                            elif log_abs_improvement >= 0:
                                idx = 1
                            elif log_abs_improvement >= -2:
                                idx = 2
                            else:
                                idx = 3

                            combined_score = weight_relative[idx] * relative_score + weight_absolute[idx] * absolute_score
                            fit_score = min_score + (max_score - min_score) * combined_score
                            return min(max_score, max(min_score, fit_score))

                        fit_score = calculate_fit_score(current_mse, baseline_mse)
                        print(f"calculated fit_score: {fit_score}")

                        if fit_score >= min_fit and baseline_code is not None:
                            new_c = LLMConceptGenerator.maybe_generate_new_concept(
                                code=str(new_function),
                                llm_call=_llm_call,
                                p_new=1.0,
                                force=True,
                                improvement_mode=True,
                                baseline_code=baseline_code,
                                current_mse=current_mse,
                                baseline_mse=baseline_mse,
                            )
                            new_c = [_copy_with_source(c, "improvement") for c in new_c]
                            all_concepts = new_c
                            to_score = [c for c in all_concepts if c.fit_score is None]
                            already_scored = [c for c in all_concepts if c.fit_score is not None]
                        else:
                            all_concepts = []
                            to_score = []
                            already_scored = []
                                    
                        # Initialize newly_scored to avoid reference errors
                        newly_scored = []
                        
                        if to_score:
                            print(f"current_mse: {current_mse}")
                            newly_scored = []
                            for c in to_score:
                                newly_scored.append(EquationConcept(
                                    name=c.name,
                                    functions=c.functions,
                                    count=c.count,
                                    confidence=c.confidence,
                                    fit_score=fit_score,
                                    metadata=c.metadata,
                                ))
                            scored = already_scored + newly_scored
                        else:
                            newly_scored = []
                            scored = already_scored

                        hl_concepts = scored
                        print(f"hl_concepts: {hl_concepts}")
                        print(f"auto_augment_library enabled")
                        if newly_scored:
                            concepts_to_add = newly_scored
                        else:
                            concepts_to_add = []
                        if baseline_mse is not None:
                            print(f"current_mse: {current_mse}, baseline_mse: {baseline_mse}")
                            if current_mse >= baseline_mse:
                                concepts_to_add = []
                                print(f"No MSE improvement (current: {current_mse:.6f}, baseline: {baseline_mse:.6f}), skipping concept library update")

                        lib = ConceptLibrary(items=list(self._concept_shared_list), max_concepts=max_concepts)
                        added = lib.add_from_concepts(
                            concepts=concepts_to_add,
                            min_fit_to_add=min_fit,
                        )
                        print(f"added: {added}")
                        if added > 0:
                            with self._concept_shared_lock:
                                while len(self._concept_shared_list) > 0:
                                    self._concept_shared_list.pop()
                                for it in lib.to_list():
                                    self._concept_shared_list.append(it)
                            if self._concept_library_path:
                                max_concepts = self.concept_llm_cfg.get('max_concepts')
                                lib = ConceptLibrary(items=lib.to_list(), path=self._concept_library_path, max_concepts=max_concepts)
                                lib.save()
                except Exception as e:
                    print(f"Error in concept library selection: {e}")
                    hl_concepts = []

                combined = (new_function.concept or []) + eq_concepts + res_concepts + hl_concepts
                
                new_function.concept = combined if combined else new_function.concept
            except Exception as e:
                # Non-fatal: concept extraction failure should not block
                print(f"Error in concept extraction: {e}")
                pass
                
            
        evaluate_time = time.time() - time_reset

        if scores_per_test:
            self._database.register_program(
                new_function,
                island_id,
                scores_per_test,
                **kwargs,
                evaluate_time=evaluate_time
            )

        else:
            profiler: profile.Profiler = kwargs.get('profiler', None)
            if profiler:
                global_sample_nums = kwargs.get('global_sample_nums', None)
                sample_time = kwargs.get('sample_time', None)
                new_function.global_sample_nums = global_sample_nums
                new_function.score = None
                new_function.sample_time = sample_time
                new_function.evaluate_time = evaluate_time
                profiler.register_function(new_function)

def _rename_dso_variables(self, equation_str: str, var_names: list[str]) -> str:
    """
    Rename variables in DSO equation to match task variable names
    
    Args:
        equation_str: The equation string with generic variable names
        var_names: List of actual variable names
        
    Returns:
        Equation string with renamed variables
    """
    import re
    
    # DSO typically uses x0, x1, x2, etc. for variables
    for i, var_name in enumerate(var_names):
        pattern = r'\bx' + str(i+1) + r'\b'
        equation_str = re.sub(pattern, var_name, equation_str)
    
    return equation_str

def _rename_pysr_variables(self, equation_str: str, var_names: list[str]) -> str:
    """
    Rename variables in PySR equation to match task variable names
    
    Args:
        equation_str: The equation string with generic variable names
        var_names: List of actual variable names
        
    Returns:
        Equation string with renamed variables
    """
    import re
    
    # PySR uses x0, x1, x2, etc. for variables
    for i, var_name in enumerate(var_names):
        pattern = r'\bx' + str(i) + r'\b'
        equation_str = re.sub(pattern, var_name, equation_str)
    
    return equation_str
