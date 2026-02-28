import os
# Limit BLAS threads early to avoid CPU oversubscription across many processes
os.environ.setdefault("OMP_NUM_THREADS", "5")
os.environ.setdefault("MKL_NUM_THREADS", "5")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "5")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "5")
import sys
import yaml
from pathlib import Path
import multiprocessing as mp
from typing import List
from datetime import datetime
from argparse import ArgumentParser, Namespace

from bench.datamodules import get_datamodule
from bench.pipelines import EvaluationPipeline

from dotenv import load_dotenv
load_dotenv()

def _init_searcher(local_searcher_cfg: Namespace, api_key, searcher_log_path: Path, temp_dir: Path, dataset_name: str, ds_root_folder: str):
    if local_searcher_cfg.class_name == 'LLMSRSearcher':
        sys.path.append(os.path.join(os.path.dirname(__file__), "methods"))
        from methods.llmsr.searcher import LLMSRSearcher
        from methods.llmsr import config, sampler
        exp_conf = config.ExperienceBufferConfig(
            num_islands=local_searcher_cfg.num_islands
        )
        cfg = config.Config(
            experience_buffer=exp_conf,
            use_api = local_searcher_cfg.api_type != 'local', 
            api_model = local_searcher_cfg.api_model,
            samples_per_prompt = local_searcher_cfg.samples_per_prompt,
        )
        sampler_class = lambda samples_per_prompt: sampler.LocalLLM(
            samples_per_prompt=samples_per_prompt,
            local_llm_url=local_searcher_cfg.api_url,
            api_url=local_searcher_cfg.api_url,
            api_key=api_key,
            thinking_enabled=getattr(local_searcher_cfg, 'thinking_enabled', False),
        )
        return LLMSRSearcher(local_searcher_cfg.name,
                             cfg, 
                             sampler_class,
                             global_max_sample_num=local_searcher_cfg.global_max_sample_num, 
                             log_path=searcher_log_path)
    elif local_searcher_cfg.class_name == 'RESTARTSearcher':
        sys.path.append(os.path.join(os.path.dirname(__file__), "methods"))
        from methods.RESTART.searcher import RESTARTSearcher
        from methods.RESTART import config, sampler
        exp_conf = config.ExperienceBufferConfig(
            num_islands=local_searcher_cfg.num_islands,
            reset_period=getattr(local_searcher_cfg, 'reset_period', 4 * 60 * 60),
            include_params=getattr(local_searcher_cfg, 'include_params', False),
            num_concepts_in_prompt_header=getattr(local_searcher_cfg, 'num_concepts_in_prompt_header', 5)
        )
        # Build optional init config (convert dict/Namespace to InitConfig)
        init_cfg = None
        if hasattr(local_searcher_cfg, 'init') and local_searcher_cfg.init is not None:
            try:
                init_raw = local_searcher_cfg.init
                if isinstance(init_raw, dict):
                    init_cfg = config.InitConfig(**init_raw)
                else:
                    # Fallback for Namespace or objects with attributes
                    init_type = getattr(init_raw, 'type', None)
                    init_timeout = getattr(init_raw, 'e2e_timeout', 120)
                    init_cfg = config.InitConfig(type=init_type, e2e_timeout=int(init_timeout))
            except Exception:
                init_cfg = None
        cfg = config.Config(
            experience_buffer=exp_conf,
            use_api = local_searcher_cfg.api_type != 'local', 
            api_model = local_searcher_cfg.api_model,
            api_url = local_searcher_cfg.api_url,
            api_key = api_key,
            samples_per_prompt = local_searcher_cfg.samples_per_prompt,
            residual_config=getattr(local_searcher_cfg, 'residual_config', None),
            concept_llm=local_searcher_cfg.concept_llm,
            init=init_cfg,
        )
        sampler_class = lambda samples_per_prompt: sampler.LocalLLM(
            samples_per_prompt=samples_per_prompt,
            local_llm_url=local_searcher_cfg.api_url,
            api_url=local_searcher_cfg.api_url,
            api_key=api_key,
            thinking_enabled=getattr(local_searcher_cfg, 'thinking_enabled', False),
        )
        return RESTARTSearcher(local_searcher_cfg.name,
                             cfg, 
                             sampler_class,
                             global_max_sample_num=local_searcher_cfg.global_max_sample_num, 
                             log_path=searcher_log_path)
    elif local_searcher_cfg.class_name == 'LasrSearcher':
        sys.path.append(os.path.join(os.path.dirname(__file__), "methods"))
        from methods.lasr.searcher import LasrSearcher
        return LasrSearcher(
            name=local_searcher_cfg.name,
            api_key=api_key,
            model=local_searcher_cfg.api_model,
            model_url=local_searcher_cfg.api_url,
            prompts_path='methods/lasr/prompts/',
            log_path=searcher_log_path,
            temp_dir=temp_dir,
            num_iterations=local_searcher_cfg.num_iterations,
            num_populations=local_searcher_cfg.num_populations,
            llm_weight=local_searcher_cfg.llm_weight,
            early_stopping_condition=local_searcher_cfg.early_stopping_condition,
            max_num_samples=local_searcher_cfg.max_num_samples,
        )
    elif local_searcher_cfg.class_name == 'SGASearcher':
        sys.path.append(os.path.join(os.path.dirname(__file__), "methods",  "sga_sr"))
        from methods.sga_sr.searcher import SGASearcher
        return SGASearcher(
            name=local_searcher_cfg.name,
            root=Path("methods/sga_sr").absolute(),
            path=str(searcher_log_path.absolute()),
            python_path=os.environ['SGA_PYTHON_PATH'],
            dataset_name=dataset_name,
            dataset_path=ds_root_folder,
            llm_api_url=local_searcher_cfg.api_url,
            llm_model=local_searcher_cfg.api_model,
            llm_api_key=api_key,
        )
    elif local_searcher_cfg.class_name == 'E2ESearcher':
        sys.path.append(os.path.join(os.path.dirname(__file__), "methods"))
        from methods.e2e.searcher import E2ESearcher
        return E2ESearcher(
            name=local_searcher_cfg.name,
            model_path=getattr(local_searcher_cfg, 'model_path', 'e2e.pt'),
            max_input_points=getattr(local_searcher_cfg, 'max_input_points', 200),
            n_trees_to_refine=getattr(local_searcher_cfg, 'n_trees_to_refine', 10),
            rescale=getattr(local_searcher_cfg, 'rescale', True),
            max_num_samples=getattr(local_searcher_cfg, 'max_num_samples', 2000),
            log_path=searcher_log_path,
            timeout=getattr(local_searcher_cfg, 'timeout', 300),
            max_retries=getattr(local_searcher_cfg, 'max_retries', 3)
        )
    elif local_searcher_cfg.class_name == 'KANSearcher':
        sys.path.append(os.path.join(os.path.dirname(__file__), "methods"))
        from methods.kan.searcher import KANSearcher
        return KANSearcher(
            name=local_searcher_cfg.name,
            width=getattr(local_searcher_cfg, 'width', [2, 5, 1]),
            grid=getattr(local_searcher_cfg, 'grid', 5),
            k=getattr(local_searcher_cfg, 'k', 3),
            seed=getattr(local_searcher_cfg, 'seed', 0),
            epochs=getattr(local_searcher_cfg, 'epochs', 300),
            lr=getattr(local_searcher_cfg, 'lr', 1e-3),
            lambda_l1=getattr(local_searcher_cfg, 'lambda_l1', 1e-4),
            lambda_entropy=getattr(local_searcher_cfg, 'lambda_entropy', 1e-4),
            max_num_samples=getattr(local_searcher_cfg, 'max_num_samples', None),
            log_path=searcher_log_path,
            timeout=getattr(local_searcher_cfg, 'timeout', 600),
            max_retries=getattr(local_searcher_cfg, 'max_retries', 3)
        )
    elif local_searcher_cfg.class_name == 'PySRSearcher':
        sys.path.append(os.path.join(os.path.dirname(__file__), "methods"))
        from methods.pysr.searcher import PySRSearcher
        
        # Build parameters dict with only specified config values
        params = {
            'name': local_searcher_cfg.name,
            'log_path': searcher_log_path,
            'timeout': getattr(local_searcher_cfg, 'timeout', 1800),
            'max_retries': getattr(local_searcher_cfg, 'max_retries', 3),
            'pysr_params': getattr(local_searcher_cfg, 'pysr_params', None),
            'max_num_samples': getattr(local_searcher_cfg, 'max_num_samples', None)
        }
        return PySRSearcher(**params)
    elif local_searcher_cfg.class_name == 'DSOSearcher':
        sys.path.append(os.path.join(os.path.dirname(__file__), "methods"))
        from methods.dso.searcher import DSOSearcher
        # Build parameters dict with only specified config values
        params = {
            'name': local_searcher_cfg.name,
            'log_path': searcher_log_path,
            'timeout': getattr(local_searcher_cfg, 'timeout', 1800),
            'max_retries': getattr(local_searcher_cfg, 'max_retries', 3),
            'dso_params': getattr(local_searcher_cfg, 'dso_params', None),
            'max_num_samples': getattr(local_searcher_cfg, 'max_num_samples', None),
            'dso_python_path': getattr(local_searcher_cfg, 'dso_python_path', '/home/user/anaconda3/envs/dso_env/bin/python')
        }
        return DSOSearcher(**params)
    else:
        raise ValueError


def _worker_run(worker_idx: int,
                local_searcher_cfg: Namespace,
                dataset_name: str,
                ds_root_folder,
                api_key,
                output_path_str: str,
                searcher_log_path_str: str,
                temp_dir_str: str,
                problem_ids: List[str]):
    # Reconstruct objects inside subprocess
    output_path = Path(output_path_str)
    searcher_log_path = Path(searcher_log_path_str)
    temp_dir_local = Path(temp_dir_str)
    # Setup datamodule
    dm_local = get_datamodule(name=dataset_name, root_folder=ds_root_folder)
    dm_local.setup()
    # Build searcher
    searcher_local = _init_searcher(local_searcher_cfg, api_key, searcher_log_path, temp_dir_local, dataset_name, ds_root_folder)
    # Filter problems for this worker
    problem_ids_set = set(map(str, problem_ids))
    problems_local = [p for p in dm_local.problems if str(p.equation_idx) in problem_ids_set]
    # Run evaluation on this subset with shared result file (no suffix)
    pipeline_local = EvaluationPipeline()
    pipeline_local.evaluate_problems(problems_local, 
                               searcher_local, 
                               output_path,
                               result_file_subfix="",
                               dataset_name=dm_local.name,
                               searcher_name=local_searcher_cfg.name,
                               searcher_cfg=local_searcher_cfg)

def main():
    parser = ArgumentParser()
    parser.add_argument('--searcher_config', type=str, required=True)
    parser.add_argument('--dataset', type=str, required=True)
    parser.add_argument('--ds_root_folder', type=str, default=None)
    parser.add_argument('--resume_from', type=str, default=None)
    parser.add_argument('--problem_name', type=str, default=None, help='Single problem name or comma-separated list of problem names')
    parser.add_argument('--local_llm_port', type=int, default=None)
    parser.add_argument('--num_workers', type=int, default=None, help='Number of parallel workers to evaluate multiple problems concurrently; default=min(available CPU, num_problems)')
    args = parser.parse_args()

    now = datetime.now()
    now_str = now.strftime("%m-%d-%Y_%H-%M-%S-%f")

    dm = get_datamodule(name=args.dataset, root_folder=args.ds_root_folder)
    dm.setup()

    # Load searcher configuration from yaml file
    with open(args.searcher_config) as f:
        searcher_cfg = yaml.safe_load(f)
    searcher_cfg = Namespace(**searcher_cfg)

    # Set up output directories for logging results
    # If not resuming from previous run:
    #   - Create new timestamped output directory under logs/{dataset}/{searcher}/
    # If resuming:
    #   - Use existing directory specified by resume_from argument
    # Creates search_logs subdirectory and sets searcher's log path
    if args.resume_from is None:
        output_path = Path(f"logs/{dm.name}/{searcher_cfg.name}/{now_str}")
        output_path.mkdir(parents=True, exist_ok=True)
    else:
        output_path = Path(args.resume_from)
    searcher_log_path = output_path / "search_logs"
    searcher_log_path.mkdir(exist_ok=True, parents=True)

    temp_dir = Path("logs/tmp")
    temp_dir.mkdir(exist_ok=True, parents=True)

    # Set API key based on the searcher configuration type
    # hfinf: HuggingFace Inference API
    # vllm: Local VLLM server
    # openai: OpenAI API
    if searcher_cfg.api_type == "hfinf":
        api_key = os.environ['HFINF_API_KEY']
    elif searcher_cfg.api_type == "vllm":
        api_key = os.environ.get('VLLM_API_KEY', 'token-abc123')
        searcher_cfg.api_url = searcher_cfg.api_url.format(args.local_llm_port)
    elif searcher_cfg.api_type == "openai":
        api_key = os.environ['OPENAI_API_KEY']
    else:
        api_key = None



    # Defer searcher initialization to after helpers are defined (avoids duplication)
    searcher = None

# Filter problems based on command line arguments:
# - If problem_name is specified, only keep that specific problem
# - Otherwise use all problems from the dataset
    problems = dm.problems
    if args.problem_name is not None:
        # Support single name or comma-separated list, compare as strings for robustness
        problem_name_tokens = [s.strip() for s in str(args.problem_name).split(',') if s.strip()]
        problems = [p for p in problems if str(p.equation_idx) in problem_name_tokens]
    print(f"Total number of problems: {len(problems)}")





    # Parallelize across problems if multiple workers requested/available
    num_available = mp.cpu_count() or 1
    num_problems = len(problems)
    requested_workers = args.num_workers if args.num_workers is not None else min(num_available, num_problems)

    if requested_workers <= 1 or num_problems <= 1:
        # Sequential execution (original behavior)
        try:
            searcher = _init_searcher(searcher_cfg, api_key, searcher_log_path, temp_dir, args.dataset, args.ds_root_folder)
            pipeline = EvaluationPipeline()
            pipeline.evaluate_problems(problems, 
                                       searcher, 
                                       output_path,
                                       dataset_name=dm.name,
                                       searcher_name=searcher_cfg.name,
                                       searcher_cfg=searcher_cfg)
        finally:
            pass
    else:
        # Prepare problem id chunks (disjoint partitions)
        all_ids = [str(p.equation_idx) for p in problems]
        num_workers = min(requested_workers, max(1, len(all_ids)))
        chunks: List[List[str]] = [[] for _ in range(num_workers)]
        for idx, pid in enumerate(all_ids):
            chunks[idx % num_workers].append(pid)

        # Spawn workers
        procs: List[mp.Process] = []
        for widx, chunk in enumerate(chunks):
            if not chunk:
                continue
            p = mp.Process(target=_worker_run, args=(widx,
                                                    searcher_cfg,
                                                    args.dataset,
                                                    args.ds_root_folder,
                                                    api_key,
                                                    str(output_path),
                                                    str(searcher_log_path),
                                                    str(temp_dir),
                                                    chunk))
            p.start()
            procs.append(p)
        # Join workers
        for p in procs:
            p.join()


if __name__ == "__main__":
    # Optional: keep default start method for top-level workers; E2E uses spawn context explicitly
    # mp.set_start_method("spawn", force=False)
    main()
