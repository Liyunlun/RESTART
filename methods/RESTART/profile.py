# profile the experiment with tensorboard

from __future__ import annotations

import os.path
from typing import List, Dict
import math
import logging
import json
import numpy as np
from methods.RESTART import code_manipulation
from torch.utils.tensorboard import SummaryWriter

# import wandb

class Profiler:
    def __init__(
            self,
            log_dir: str | None = None,
            pkl_dir: str | None = None,
            max_log_nums: int | None = None,
            wandb_run=None,
            max_sample_nums: int | None = None,
    ):
        """
        Args:
            log_dir     : folder path for tensorboard log files.
            pkl_dir     : save the results to a pkl file.
            max_log_nums: stop logging if exceeding max_log_nums.
        """
        logging.getLogger().setLevel(logging.INFO)
        self._log_dir = log_dir
        self._json_dir = os.path.join(log_dir, 'samples')
        os.makedirs(self._json_dir, exist_ok=True)
        # Milestone directory for snapshotting best results
        self._milestone_dir = os.path.join(log_dir, 'milestones')
        os.makedirs(self._milestone_dir, exist_ok=True)
        self._max_log_nums = max_log_nums
        self._num_samples = 0
        self._cur_best_program_sample_order = None
        self._cur_best_program_score = -np.inf
        self._cur_best_program_str = None
        self._evaluate_success_program_num = 0
        self._evaluate_failed_program_num = 0
        self._tot_sample_time = 0
        self._tot_evaluate_time = 0
        self._all_sampled_functions: Dict[int, code_manipulation.Function] = {}

        if log_dir:
            self._writer = SummaryWriter(log_dir=log_dir)

        self._each_sample_best_program_score = []
        self._each_sample_evaluate_success_program_num = []
        self._each_sample_evaluate_failed_program_num = []
        self._each_sample_tot_sample_time = []
        self._each_sample_tot_evaluate_time = []
        
        # Milestone configuration
        self._max_sample_nums = max_sample_nums
        self._milestone_thresholds: Dict[str, int] = {}
        self._milestones_recorded: Dict[str, bool] = {"25": False, "50": False, "75": False}
        self._milestone_snapshots: Dict[str, Dict] = {}
        if self._max_sample_nums is not None and self._max_sample_nums > 0:
            # Use round to get closest integer thresholds
            self._milestone_thresholds = {
                "25": max(1, int(round(self._max_sample_nums * 0.25))),
                "50": max(1, int(round(self._max_sample_nums * 0.50))),
                "75": max(1, int(round(self._max_sample_nums * 0.75))),
            }
        
        # Wandb support
        self.wandb_run = wandb_run
        if self.wandb_run is not None:
            import wandb
            self.text_table = wandb.Table(columns=["step", "score","MSE", "function", "sample_time", "evaluate_time", "residual_function", "residual_mse"])

        # self.run = wandb.init(
        #     # Set the project where this run will be logged
        #     project="llmsr-feynman-llama3.2-1b-instruct",
        #     name=log_dir.split("/")[-1],
        #     # Track hyperparameters and run metadata
        #     # config={
        #     #     "learning_rate": 0.01,
        #     #     "epochs": 10,
        #     # },
        # )
        # self.text_table = wandb.Table(columns=["step", "score", "text"])

    def _write_tensorboard(self, current_function=None):
        if not self._log_dir:
            return

        self._writer.add_scalar(
            'Best Score of Function',
            self._cur_best_program_score,
            global_step=self._num_samples
        )
        self._writer.add_scalars(
            'Legal/Illegal Function',
            {
                'legal function num': self._evaluate_success_program_num,
                'illegal function num': self._evaluate_failed_program_num
            },
            global_step=self._num_samples
        )
        self._writer.add_scalars(
            'Total Sample/Evaluate Time',
            {'sample time': self._tot_sample_time, 'evaluate time': self._tot_evaluate_time},
            global_step=self._num_samples
        )
        
        # Log the function_str
        self._writer.add_text(
            'Best Function String',
            self._cur_best_program_str,
            global_step=self._num_samples
        )

        # Wandb logging
        if self.wandb_run is not None:
            log_dict = {
                'metrics/best_score': self._cur_best_program_score,
                'metrics/best_mse': -self._cur_best_program_score,
                'metrics/success_programs': self._evaluate_success_program_num,
                'metrics/failed_programs': self._evaluate_failed_program_num,
                'metrics/total_sample_time': self._tot_sample_time,
                'metrics/total_evaluate_time': self._tot_evaluate_time,
                'metrics/sample_efficiency': self._cur_best_program_score / max(self._num_samples, 1),
                'metrics/success_rate': self._evaluate_success_program_num / max(self._num_samples, 1),
            }
            
            # Add residual analysis metrics if available for the current sample
            if current_function is not None:
                if hasattr(current_function, 'residual_analysis') and current_function.residual_analysis is not None:
                    residual_info = current_function.residual_analysis
                    log_dict.update({
                        'residual/function': residual_info.get('residual_function', 'N/A'),
                        'residual/mse_loss': residual_info.get('residual_function_MSE_loss', None),
                    })
                    
                # Add parameter information if available for current sample
                if hasattr(current_function, 'params') and current_function.params is not None:
                    params = current_function.params
                    if isinstance(params, (list, np.ndarray)) and len(params) > 0:
                        log_dict['parameters/num_params'] = len(params)
                        # Log first few parameters for inspection
                        for i, param in enumerate(params[:5]):  # Log first 5 parameters
                            log_dict[f'parameters/param_{i}'] = float(param) if not np.isnan(param) else 0.0
            
            self.wandb_run.log(log_dict, step=self._num_samples)

    def _write_json(self, programs: code_manipulation.Function):
        sample_order = programs.global_sample_nums
        sample_order = sample_order if sample_order is not None else 0
        function_str = str(programs)
        score = programs.score
        prompt = getattr(programs, 'prompt', None)
        response = getattr(programs, 'response', None)
        content = {
            'sample_order': sample_order,
            'function': function_str,
            'score': score,
            'prompt': prompt,
            'response': response
        }
        if score is not None:
            mse = -score
        else:
            mse = None
        path = os.path.join(self._json_dir, f'samples_{sample_order}.json')
        with open(path, 'w') as json_file:
            json.dump(content, json_file, indent=2, ensure_ascii=False)
        
        # Add to wandb table
        if self.wandb_run is not None and hasattr(self, 'text_table'):
            sample_time = getattr(programs, 'sample_time', None)
            evaluate_time = getattr(programs, 'evaluate_time', None)
            
            # Extract residual analysis information
            residual_function = "N/A"
            residual_mse = None
            if hasattr(programs, 'residual_analysis') and programs.residual_analysis is not None:
                residual_function = programs.residual_analysis.get('residual_function', "N/A")
                residual_mse = programs.residual_analysis.get('residual_function_MSE_loss', None)
            
            self.text_table.add_data(sample_order, score, mse, function_str, sample_time, evaluate_time, 
                                   residual_function, residual_mse)

    def register_function(self, programs: code_manipulation.Function):
        if self._max_log_nums is not None and self._num_samples >= self._max_log_nums:
            return

        sample_orders: int = programs.global_sample_nums
        if sample_orders not in self._all_sampled_functions:
            self._num_samples += 1
            self._all_sampled_functions[sample_orders] = programs
            self._record_and_verbose(sample_orders)
            self._write_tensorboard(current_function=programs)
            self._write_json(programs)
            self._maybe_record_milestones(current_sample_order=sample_orders)

    def _record_and_verbose(self, sample_orders: int):
        function = self._all_sampled_functions[sample_orders]
        function_str = str(function).strip('\n')
        sample_time = function.sample_time
        evaluate_time = function.evaluate_time
        score = function.score
        # log attributes of the function
        print(f'================= Evaluated Function =================')
        print(f'{function_str}')
        print(f'------------------------------------------------------')
        print(f'Score        : {str(score)}')
        print(f'Sample time  : {str(sample_time)}')
        print(f'Evaluate time: {str(evaluate_time)}')
        print(f'Sample orders: {str(sample_orders)}')
        print(f'======================================================\n\n')

        # update best function in curve
        # Initialize best program string on first record to avoid None in tensorboard text
        if self._cur_best_program_str is None:
            self._cur_best_program_str = function_str
        if function.score is not None and score > self._cur_best_program_score:
            self._cur_best_program_score = score
            self._cur_best_program_sample_order = sample_orders
            self._cur_best_program_str = function_str

        # update statistics about function
        if score:
            self._evaluate_success_program_num += 1
        else:
            self._evaluate_failed_program_num += 1

        if sample_time:
            self._tot_sample_time += sample_time
        if evaluate_time:
            self._tot_evaluate_time += evaluate_time

    def _maybe_record_milestones(self, current_sample_order: int) -> None:
        """If we have passed any milestone thresholds, snapshot the current best."""
        if not self._milestone_thresholds:
            return
        if current_sample_order is None:
            return
        # Iterate in ascending order to ensure 25 -> 50 -> 75
        for label in ["25", "50", "75"]:
            if self._milestones_recorded.get(label, False):
                continue
            threshold = self._milestone_thresholds.get(label)
            if threshold is None:
                continue
            if current_sample_order >= threshold:
                self._record_milestone_snapshot(label)
                self._milestones_recorded[label] = True

    def _record_milestone_snapshot(self, label: str) -> None:
        """Write a JSON snapshot of the best-so-far program at the given milestone label."""
        # Determine current best
        best_order = self._cur_best_program_sample_order
        if best_order is None:
            return
        best_function = self._all_sampled_functions.get(best_order)
        if best_function is None:
            return
        # Build content similar to _write_json with extra fields
        function_str = str(best_function)
        score = best_function.score
        mse = -score if score is not None else None
        #prompt = getattr(best_function, 'prompt', None)
        #response = getattr(best_function, 'response', None)
        content = {
            'milestone': label,
            'threshold': self._milestone_thresholds.get(label),
            'best_sample_order': best_order,
            'function': function_str,
            'score': score,
            'mse': mse,
            #'prompt': prompt,
            #'response': response,
        }
        # # Residual analysis if present
        # if hasattr(best_function, 'residual_analysis') and best_function.residual_analysis is not None:
        #     content['residual_analysis'] = best_function.residual_analysis
        # # Parameters if present
        # if hasattr(best_function, 'params') and best_function.params is not None:
        #     try:
        #         content['params'] = list(best_function.params)
        #     except Exception:
        #         pass
        # Write JSON
        path = os.path.join(self._milestone_dir, f'best_at_{label}.json')
        with open(path, 'w') as json_file:
            json.dump(content, json_file, indent=2, ensure_ascii=False)
        # Save in-memory snapshot for programmatic access
        self._milestone_snapshots[label] = {
            'milestone': label,
            'threshold': self._milestone_thresholds.get(label),
            'best_program_sample_order': best_order,
            'best_program_score': score,
            'program_str': function_str,
        }
        # Optional: log to wandb
        if self.wandb_run is not None:
            log_payload = {
                f'milestones/{label}_best_score': score if score is not None else float('-inf'),
                f'milestones/{label}_best_mse': mse if mse is not None else None,
                f'milestones/{label}_best_order': best_order,
            }
            self.wandb_run.log(log_payload, step=self._num_samples)
