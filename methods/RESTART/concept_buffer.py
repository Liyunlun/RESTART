"""Concept Buffer utilities for symbolic regression.

This module provides two minimal, self-contained primitives to enable concept
tracking in the RESTART pipeline without imposing any usage pattern on the rest of
the system:

- ``ConceptApplication``: an immutable record that captures how a high-level
  mathematical concept (e.g., dimensional analysis, combining like terms,
  logarithmic linearization) was applied when evolving an equation.
- ``ConceptBuffer``: a lightweight in-memory store for ``ConceptApplication``
  records. It exposes convenience helpers for attaching concept history to a
  ``code_manipulation.Function`` and for rendering a compact docstring block
  that can be embedded in prompts.

These utilities are intentionally decoupled and have NO side-effects. Other
components (e.g., prompt generation) can optionally import and call them.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterable, List, Mapping, Optional, Set, Dict, Tuple, Callable
import time
import textwrap
import ast
import json
import re
import random


@dataclass
class EquationConcept:
    """A high-level building block present in an equation.

    Example names include: "Trigonometric", "Exponential", "Logarithmic",
    "Power", "Polynomial", "Rational", etc.

    - ``functions`` lists concrete functions or operators that evidence this
      concept (e.g., ["sin", "cos"], or ["**"]).
    - ``count`` aggregates the number of occurrences detected in the code.
    """

    name: str
    functions: Tuple[str, ...] = ()
    count: int = 1
    confidence: Optional[float] = None
    fit_score: Optional[float] = None  # 0-100 alignment score (LLM-evaluated)
    metadata: Optional[Mapping[str, Any]] = None
    timestamp_s: float = field(default_factory=lambda: float(time.time()))

# Backward-compatible alias expected by code_manipulation.Function
ConceptApplication = EquationConcept


class ConceptBuffer:
    """In-memory store of concept applications, grouped by function name.

    This class is intentionally simple: it offers append-only recording and
    basic retrieval/formatting utilities. It does not implement scoring,
    eviction, or persistence; callers can build those policies on top.
    """

    def __init__(self) -> None:
        # Map function name -> {concept_name -> EquationConcept}
        self._history: dict[str, Dict[str, EquationConcept]] = {}

    # ----------------------------- Recording ---------------------------------
    def add(self, function_name: str, concept: EquationConcept) -> None:
        """Record a detected concept under ``function_name`` (aggregated)."""
        table = self._history.setdefault(function_name, {})
        if concept.name in table:
            prev = table[concept.name]
            table[concept.name] = EquationConcept(
                name=prev.name,
                functions=tuple(sorted(set(prev.functions) | set(concept.functions))),
                count=prev.count + concept.count,
                confidence=concept.confidence or prev.confidence,
                metadata=prev.metadata or concept.metadata,
                timestamp_s=concept.timestamp_s,
            )
        else:
            table[concept.name] = concept

    def extend(self, function_name: str, concepts: Iterable[EquationConcept]) -> None:
        for c in concepts:
            self.add(function_name, c)

    # ----------------------------- Retrieval ---------------------------------
    def get(self, function_name: str) -> List[EquationConcept]:
        table = self._history.get(function_name, {})
        return list(table.values())

    def get_recent(self, function_name: str, limit: int = 5) -> List[EquationConcept]:
        # Concepts are aggregated; return up to ``limit`` concepts sorted by count desc
        values = list(self._history.get(function_name, {}).values())
        values.sort(key=lambda c: c.count, reverse=True)
        return values[: max(0, limit)]

    # ---------------------------- Presentation --------------------------------
    @staticmethod
    def to_docstring_block(
        applications: Iterable[EquationConcept],
        show_confidence: bool = False,
        show_fit: bool = True,
    ) -> str:
        """Render a compact, readable block for inclusion in a docstring.

        The returned string starts with a section header and then bullets for
        each application, keeping lines short to fit typical LLM prompt widths.
        """
        apps = list(applications)
        if not apps:
            return ""
        if show_fit and not show_confidence:
            lines: list[str] = [
                "    Top scoring concepts for the problem:",
            ]
        elif not show_fit and not show_confidence:
            lines: list[str] = [
                "    Top fitting concept for equation:",
            ]
        else:
            lines: list[str] = [
                "    Concept history notes:",
            ]
        for app in apps:
            funcs = ", ".join(app.functions) if app.functions else "-"
            #cnt = f" (count: {app.count})" if app.count is not None else ""
            #conf = (
            #    f", confidence: {app.confidence:.2f}"
            #    if show_confidence and app.confidence is not None
            #    else ""
            #)
            score = (
                f", fit: {app.fit_score:.0f}/100" if show_fit and app.fit_score is not None else ""
            )
            header = f"        - {app.name}{score}"
            
            # Add definition if available
            definition = (app.metadata or {}).get("definition", "") if app.metadata else ""
            if definition:
                def_wrapped = textwrap.fill(f"            definition: {definition}", width=100, subsequent_indent="                ")
                lines.append(header)
                lines.append(def_wrapped)
            else:
                lines.append(header)
            
            # Add functions
            detail = f"            functions: {funcs}"
            wrapped = textwrap.fill(detail, width=100, subsequent_indent="                ")
            lines.append(wrapped)

        # Prefix with indentation so it can be concatenated inside a Python docstring.
        return "\n" + "\n".join(lines)

    # -------------------------- Integration helpers --------------------------
    def attach_to_function(self, function_obj: Any, function_name: Optional[str] = None, limit: int = 5) -> None:
        """Attach recent concept applications to a ``code_manipulation.Function``.

        If ``function_obj`` has a ``concept`` attribute (as defined in
        ``code_manipulation.Function``), this method appends recent
        ``ConceptApplication`` records to it. This is a no-op if that attribute
        does not exist.
        """
        try:
            fname = function_name or getattr(function_obj, "name", None)
            if not fname:
                return
            recent = self.get_recent(fname, limit=limit)
            if hasattr(function_obj, "concept") and recent:
                cur = list(getattr(function_obj, "concept") or [])
                setattr(function_obj, "concept", cur + recent)
        except Exception:
            # Avoid surfacing integration errors; callers can inspect state if needed.
            pass

    # -------------------------- Concept detection ----------------------------
    @staticmethod
    def detect_concepts_from_code(code: str) -> List[EquationConcept]:
        """Heuristically detect high-level concepts from Python code.

        This looks at function calls (e.g., ``sin``, ``exp``) and operators
        (``+``, ``*``, ``/``, ``**``) to infer broad categories.
        """
        try:
            tree = ast.parse(code)
        except Exception:
            return []

        called_funcs: List[str] = []
        ops: List[str] = []

        class _Visitor(ast.NodeVisitor):
            def visit_Call(self, node: ast.Call) -> None:
                fname = None
                if isinstance(node.func, ast.Name):
                    fname = node.func.id
                elif isinstance(node.func, ast.Attribute):
                    fname = node.func.attr
                if fname is not None:
                    called_funcs.append(fname)
                self.generic_visit(node)

            def visit_BinOp(self, node: ast.BinOp) -> None:
                if isinstance(node.op, ast.Add):
                    ops.append("+")
                elif isinstance(node.op, ast.Sub):
                    ops.append("-")
                elif isinstance(node.op, ast.Mult):
                    ops.append("*")
                elif isinstance(node.op, ast.Div):
                    ops.append("/")
                elif isinstance(node.op, ast.Pow):
                    ops.append("**")
                self.generic_visit(node)

        _Visitor().visit(tree)

        func_set: Set[str] = set(f.lower() for f in called_funcs)
        op_set: Set[str] = set(ops)

        concepts: Dict[str, EquationConcept] = {}

        def _add(name: str, functions: Iterable[str]):
            key = name
            funcs_t = tuple(sorted(set(functions)))
            if key in concepts:
                prev = concepts[key]
                concepts[key] = EquationConcept(name=prev.name,
                                                functions=tuple(sorted(set(prev.functions) | set(funcs_t))),
                                                count=prev.count + 1)
            else:
                concepts[key] = EquationConcept(name=name, functions=funcs_t, count=1)

        # Simple function-based buckets
        trig = {"sin", "cos", "tan", "asin", "acos", "atan", "sinh", "cosh", "tanh"}
        if func_set & trig:
            _add("Trigonometric", func_set & trig)

        if {"exp"} & func_set:
            _add("Exponential", ["exp"])

        logs = {"log", "log10", "log2"}
        if func_set & logs:
            _add("Logarithmic", func_set & logs)

        roots = {"sqrt"}
        if func_set & roots:
            _add("Root", func_set & roots)

        power_funcs = {"pow"}
        if func_set & power_funcs or "**" in op_set:
            _add("Power", list((func_set & power_funcs)) + (["**"] if "**" in op_set else []))

        if "/" in op_set:
            _add("Rational", ["/"])

        if "*" in op_set or "+" in op_set or "-" in op_set:
            _add("Linear/Polynomial", [op for op in op_set if op in {"+", "-", "*", "**"}])

        return list(concepts.values())

    def extract_and_add(self, function_name: str, code: str) -> List[EquationConcept]:
        concepts = self.detect_concepts_from_code(code)
        self.extend(function_name, concepts)
        return concepts


class LLMConceptGenerator:
    """Generate higher-level equation concepts using an external LLM.

    This utility keeps the core library dependency-free by requiring users to
    pass an ``llm_call`` function with the simple signature:

        ``llm_call(prompt: str) -> str``

    The returned string should be the raw model text output. We expect the model
    to return a single JSON object or array following our schema (see below).
    """

    DEFAULT_SYSTEM_PROMPT = (
        "You are a concise scientific assistant. Extract HIGH-LEVEL equation\n"
        "concepts from provided Python function code and variable context.\n"
        "Return STRICT JSON matching the schema. Do not include markdown."
    )

    @staticmethod
    def build_prompt(
        code: str,
        var_names: Iterable[str] | None = None,
        task_hint: str | None = None,
        max_concepts: int = 6,
    ) -> str:
        names = ", ".join(var_names or [])
        hint = task_hint or "Discover patterns and functional families present in the equation."
        schema = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "functions": {"type": "array", "items": {"type": "string"}},
                    "rationale": {"type": "string"},
                },
                "required": ["name"],
                "additionalProperties": False,
            },
            "maxItems": max_concepts,
        }
        return (
            f"{LLMConceptGenerator.DEFAULT_SYSTEM_PROMPT}\n\n"
            f"Task hint: {hint}\n"
            f"Variables: [{names}]\n"
            f"Python code:\n" + code + "\n\n"
            f"JSON Schema (informal): {json.dumps(schema)}\n"
            f"Return ONLY the JSON array."
        )

    @staticmethod
    def _parse_llm_json(text: str) -> List[EquationConcept]:
        # Extract first JSON array/object from text
        try:
            # quick path
            data = json.loads(text)
        except Exception:
            # fallback: find first [ ... ] block
            match = re.search(r"\[.*\]", text, re.DOTALL)
            if not match:
                return []
            try:
                data = json.loads(match.group(0))
            except Exception:
                return []

        if isinstance(data, dict):
            data = [data]
        result: List[EquationConcept] = []
        if not isinstance(data, list):
            return result
        for item in data:
            try:
                name = str(item.get("name"))
                if not name:
                    continue
                functions_raw = item.get("functions", [])
                if isinstance(functions_raw, str):
                    functions = (functions_raw,)
                else:
                    functions = tuple(str(f) for f in functions_raw if isinstance(f, str))
                rationale = item.get("rationale")
                meta: Dict[str, Any] = {}
                if rationale:
                    meta["rationale"] = rationale
                result.append(EquationConcept(name=name, functions=functions, metadata=meta))
            except Exception:
                continue
        return result

    @staticmethod
    def generate(
        code: str,
        llm_call: Callable[[str, int, float], str],
        var_names: Iterable[str] | None = None,
        task_hint: str | None = None,
        max_concepts: int = 6,
    ) -> List[EquationConcept]:
        prompt = LLMConceptGenerator.build_prompt(
            code=code, var_names=var_names, task_hint=task_hint, max_concepts=max_concepts
        )
        try:
            raw = llm_call(prompt)
        except Exception:
            return []
        concepts = LLMConceptGenerator._parse_llm_json(raw)
        return concepts

    # ---------------------- Library selection and scoring ---------------------
    @staticmethod
    def select_from_library(
        code: str,
        library: List[Dict[str, Any]],
        llm_call: Callable[[str], str],
        threshold: float = 0.8
    ) -> List[EquationConcept]:
        """Ask LLM to select the most relevant concepts from a library.

        Uses threshold-based selection instead of top-k to include all concepts above the confidence threshold.

        library: list of {"name": str, "definition": str, "functions": [str, ...]}
        threshold: minimum confidence threshold for concept selection (default: 0.8)
        Returns: list of EquationConcept with name and confidence populated.
        """
        if not library:
            return []
        schema = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "confidence": {"type": "number"},
                },
                "required": ["name"],
            },
        }
        lib_json = json.dumps(library)
        prompt = (
            "Select ALL relevant concepts (semantic + mathematical relevance) from the given library for the equation code.\n"
            "Return STRICT JSON array with objects {name, confidence}.\n"
            "Confidence is REQUIRED, must be in [0,1], and should be a calibrated probability of correctness,\n"
            "not a relative score. Be conservative: prioritize precision over recall.\n"
            f"ONLY include items you are at least {threshold} confident in. If none qualify, return an empty list.\n\n"
            f"Library: {lib_json}\n\n"
            f"Code:\n{code}\n\n"
            f"JSON Schema (informal): {json.dumps(schema)}\n"
            f"Return ONLY the JSON array."
        )
        try:
            raw = llm_call(prompt)
            parsed = json.loads(raw)
        except Exception:
            # fallback: try bracket extraction
            m = re.search(r"\[.*\]", raw if 'raw' in locals() else '', re.DOTALL)
            if not m:
                return []
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                return []
        # Create name to library item mapping for functions lookup
        name_to_lib_item = {item.get("name"): item for item in library}
        
        # Filter: keep only items with confidence >= threshold
        results: List[EquationConcept] = []
        if isinstance(parsed, list):
            for item in parsed:
                try:
                    name = str(item.get("name"))
                    conf = float(item.get("confidence")) if item.get("confidence") is not None else None
                    # Enforce threshold; drop items with missing or low confidence
                    if not name or conf is None or conf < threshold:
                        continue
                    
                    # Get functions and definition from library if available
                    lib_item = name_to_lib_item.get(name, {})
                    functions = tuple(lib_item.get("functions", []))
                    definition = lib_item.get("definition", "")
                    
                    # Create metadata with definition
                    metadata = {"definition": definition} if definition else None
                    
                    results.append(EquationConcept(
                        name=name, 
                        confidence=conf,
                        functions=functions,
                        metadata=metadata
                    ))
                except Exception:
                    continue
        return results

    @staticmethod
    def maybe_generate_new_concept(
        code: str,
        llm_call: Callable[[str], str],
        p_new: float = 0.1,
        force: bool = False,
        improvement_mode: bool = False,
        baseline_code: str = None,
        current_mse: float = None,
        baseline_mse: float = None,
    ) -> List[EquationConcept]:
        """With probability p_new (or if force) ask LLM to propose a new concept."""
        #print(f"########################maybe_generate_new_concept")
        #print(f"########################p_new: {p_new}")
        #print(f"########################force: {force}")
        #print(f"########################improvement_mode: {improvement_mode}")
        #print(f"########################baseline_code: {baseline_code}")
        #print(f"########################current_mse: {current_mse}")
        #print(f"########################baseline_mse: {baseline_mse}")
        
        if not force and random.random() > p_new:
            return []
        schema = {
            "type": "object",
            "properties": {
                "name": {
                    "type": "string",
                    "description": "A concise, descriptive name for the mathematical concept (e.g., 'Power Law', 'Exponential Decay', 'Harmonic Oscillator')"
                },
                "definition": {
                    "type": "string", 
                    "description": "A clear mathematical definition explaining what this concept represents and its key characteristics in scientific context"
                },
                "functions": {
                    "type": "string",
                    "description": "The mathematical functions, operations, or transformations that characterize this concept, or relevant Python code implementations"
                },
            },
            "required": ["name", "definition", "functions"],
        }
        if improvement_mode and baseline_code is not None and current_mse is not None and baseline_mse is not None:
            # Calculate improvement metrics
            if baseline_mse > 0:
                improvement_ratio = (baseline_mse - current_mse) / baseline_mse
                absolute_improvement = baseline_mse - current_mse
            else:
                improvement_ratio = 0.0
                absolute_improvement = 0.0
            
            prompt = (
                "Analyze the improvement between the baseline equation and the new equation, "
                "then propose ONE NEW mathematical concept that best explains the improvement.\n\n"
                f"BASELINE EQUATION (MSE: {baseline_mse:.6f}):\n{baseline_code}\n\n"
                f"NEW EQUATION (MSE: {current_mse:.6f}):\n{code}\n\n"
                f"IMPROVEMENT METRICS:\n"
                f"- Relative improvement: {improvement_ratio:.4f} ({improvement_ratio*100:.2f}%)\n"
                f"- Absolute improvement: {absolute_improvement:.6f}\n\n"
                "Based on this improvement, identify ONE key mathematical concept that likely "
                "contributed to the better performance. Focus on:\n"
                "1. New mathematical operations or functions introduced\n"
                "2. Structural changes (e.g., polynomial degree, interaction terms)\n"
                "3. Mathematical transformations or patterns\n\n"
                "Provide:\n"
                "- name: A concise mathematical concept name (e.g., 'Logarithmic Transform', 'Polynomial Interaction')\n"
                "- definition: Brief explanation of the concept and why it improves performance\n"
                "- functions: List of specific functions/operators that implement this concept\n\n"
                "Do not output other text, explanations, comments, or natural language.\n"
                "Return STRICTLY ONE JSON object following the schema below.\n\n"
                f"JSON Schema: {json.dumps(schema, indent=2)}"
            )
        else:
            # Standard concept generation prompt
            prompt = (
                "If existing concepts are insufficient, propose ONE NEW high-level concept\n"
                "that best characterizes the equation. Carefully consider the equation and\n"
                "the scientific context. Summarize and propose a definition for the concept.\n"
                "Do not simply use residual analysis as a concept. Find the high-level\n"
                "information for the equation.\n\n"
                "Do not output other text, explanations, comments, or natural language.\n"
                "Return STRICTLY ONE JSON object following the schema below.\n\n"
                f"Code:\n{code}\n\n"
                f"JSON Schema: {json.dumps(schema, indent=2)}"
            )
        try:
            raw = llm_call(prompt)
            obj = json.loads(raw)
        except Exception as e:
            print(f"Error in maybe_generate_new_concept: {e}")
            m = re.search(r"\{.*\}", raw if 'raw' in locals() else '', re.DOTALL)
            if not m:
                return []
            try:
                obj = json.loads(m.group(0))
            except Exception as e:
                print(f"Error in maybe_generate_new_concept: {e}")
                return []
        try:
            name = str(obj.get("name"))
            functions_raw = obj.get("functions", []) or []
            # Handle case where functions might be a string instead of a list
            if isinstance(functions_raw, str):
                functions = (functions_raw,)  # Wrap single string in tuple
            else:
                functions = tuple(functions_raw)
            definition = obj.get("definition")
            if not definition:
                # Generate a basic definition based on the functions if no definition provided
                if functions:
                    definition = f"Mathematical concept characterized by: {', '.join(functions)}"
                else:
                    definition = f"Mathematical concept: {name}"
            meta = {"definition": definition}
            
            # Add improvement-specific metadata if in improvement mode
            if improvement_mode and current_mse is not None and baseline_mse is not None:
                meta.update({
                    "source": "improvement_analysis",
                    "improvement_ratio": improvement_ratio if 'improvement_ratio' in locals() else 0.0,
                    "absolute_improvement": absolute_improvement if 'absolute_improvement' in locals() else 0.0,
                    "current_mse": current_mse,
                    "baseline_mse": baseline_mse
                })
            
            if name:
                concept = EquationConcept(
                    name=name, 
                    functions=functions, 
                    metadata=meta,
                    confidence=0.8 if improvement_mode else None  # Higher confidence for improvement-based concepts
                )
                return [concept]
        except Exception:
            return []
        return []

    @staticmethod
    def score_fit(
        concepts: List[EquationConcept],
        llm_call: Callable[[str], str],
        dataset: Dict[str, Any],
        var_names: List[str] = None,
    ) -> List[EquationConcept]:
        """Ask LLM to assign a 0-100 fit score for each concept based on dataset patterns.
        
        Args:
            concepts: List of concepts to score
            llm_call: Function to call LLM
            dataset: Dictionary containing 'inputs' (list of input arrays) and 'outputs' (output array).
                    Uses up to 100 data points for evaluation.
            var_names: List of variable names
        """
        if not concepts:
            return concepts
        items = [{"name": c.name, "definition": (c.metadata or {}).get("definition", ""), "functions": c.functions} for c in concepts]
        schema = {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "name": {"type": "string"},
                    "fit": {"type": "number"},
                },
                "required": ["name", "fit"],
            },
            "maxItems": len(items),
        }
        
        # Prepare dataset information for the prompt
        dataset_info = ""
        try:
            inputs = dataset['inputs']
            outputs = dataset['outputs']
            
            if inputs and outputs is not None:
                # Use up to 50 data points
                num_points = len(outputs)
                
                # Format data points for the prompt (show more points for pattern analysis)
                max_display_points = min(50, num_points)
                dataset_info = f"Dataset Analysis ({max_display_points} points):\n"
                
                # Show input variable names
                if not var_names:
                    var_names = [f"x{i+1}" for i in range(len(inputs))]
                dataset_info += f"Variables: {', '.join(var_names)} -> y\n\n"
                
                # Show sample data points
                for i in range(max_display_points):
                    point_values = []
                    for j, inp_array in enumerate(inputs):
                        if hasattr(inp_array, '__len__') and i < len(inp_array):
                            point_values.append(f"{var_names[j]}={inp_array[i]:.4f}")
                    
                    if hasattr(outputs, '__len__') and i < len(outputs):
                        output_val = outputs[i]
                        dataset_info += f"{', '.join(point_values)} -> y={output_val:.4f}\n"
                
                # Add basic statistical information
                if hasattr(outputs, '__len__') and len(outputs) > 0:
                    import numpy as np
                    y_array = np.array(outputs[:max_display_points])
                    dataset_info += f"\nOutput statistics: min={np.min(y_array):.4f}, max={np.max(y_array):.4f}, "
                    dataset_info += f"mean={np.mean(y_array):.4f}, std={np.std(y_array):.4f}\n"
                
                dataset_info += f"\nTotal data points: {num_points}"
        except Exception:
            dataset_info = "Dataset information unavailable"
        
        prompt = (
            "Analyze the mathematical patterns in the dataset and assign a FIT score [0-100] for each concept.\n"
            "The score should reflect how well each concept aligns with the mathematical relationships\n"
            "and patterns observed in the data. Consider:\n"
            "- Mathematical functions and operations that might explain the data patterns\n"
            "- Relationships between input variables and output\n"
            "- Mathematical concepts that could generate similar data patterns\n"
            "Return STRICT JSON array of {name, fit}.\n\n"
            f"Concepts to evaluate: {json.dumps(items)}\n\n"
            f"{dataset_info}\n\n"
            f"JSON Schema: {json.dumps(schema)}\n"
            f"Return ONLY the JSON array."
        )
        try:
            raw = llm_call(prompt)
            parsed = json.loads(raw)
        except Exception:
            m = re.search(r"\[.*\]", raw if 'raw' in locals() else '', re.DOTALL)
            if not m:
                return concepts
            try:
                parsed = json.loads(m.group(0))
            except Exception:
                return concepts

        name_to_fit: Dict[str, float] = {}
        if isinstance(parsed, list):
            for item in parsed:
                try:
                    n = str(item.get("name"))
                    fval = float(item.get("fit"))
                    if n:
                        # clamp 0-100
                        fval = max(0.0, min(100.0, fval))
                        name_to_fit[n] = fval
                except Exception:
                    continue
        updated: List[EquationConcept] = []
        for c in concepts:
            updated.append(EquationConcept(
                name=c.name,
                functions=c.functions,
                count=c.count,
                confidence=c.confidence,
                fit_score=name_to_fit.get(c.name, c.fit_score),
                metadata=c.metadata,
            ))
        return updated


class ConceptLibrary:
    """Utility to manage a concept library in-memory with optional persistence.

    Library item schema (includes fit score for dataset-specific libraries):
      {"name": str, "definition": str, "functions": [str, ...], "fit_score": float}
    """

    def __init__(self, items: Optional[List[Dict[str, Any]]] = None, path: Optional[str] = None, max_concepts: Optional[int] = None) -> None:
        self._items: List[Dict[str, Any]] = list(items or [])
        self._path: Optional[str] = path
        self._max_concepts: Optional[int] = max_concepts

    @staticmethod
    def _norm(name: str) -> str:
        return " ".join(name.lower().strip().split())

    def to_list(self) -> List[Dict[str, Any]]:
        return list(self._items)

    @staticmethod
    def load(path: str, max_concepts: Optional[int] = None) -> "ConceptLibrary":
        try:
            with open(path, "r", encoding="utf-8") as f:
                data = json.load(f)
            if not isinstance(data, list):
                data = []
        except Exception:
            data = []
        return ConceptLibrary(items=data, path=path, max_concepts=max_concepts)

    def save(self) -> None:
        if not self._path:
            return
        try:
            with open(self._path, "w", encoding="utf-8") as f:
                json.dump(self._items, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def _index(self) -> Dict[str, int]:
        idx: Dict[str, int] = {}
        for i, it in enumerate(self._items):
            name = str(it.get("name", ""))
            idx[self._norm(name)] = i
        return idx

    def _evict_lowest_fit_concepts(self, num_to_evict: int) -> None:
        """Remove concepts with lowest fit_score to make room for new ones."""
        if num_to_evict <= 0 or not self._items:
            return
        
        # Sort items by fit_score (ascending), with None/missing fit_score treated as 0
        def get_fit_score(item: Dict[str, Any]) -> float:
            fit_score = item.get("fit_score")
            if fit_score is None:
                return 0.0
            try:
                return float(fit_score)
            except (ValueError, TypeError):
                return 0.0
        
        # Sort by fit_score ascending, then by name for deterministic ordering
        sorted_items = sorted(self._items, key=lambda x: (get_fit_score(x), x.get("name", "")))
        
        # Remove the lowest scoring items
        num_to_remove = min(num_to_evict, len(sorted_items))
        self._items = sorted_items[num_to_remove:]

    def add_from_concepts(
        self,
        concepts: List[EquationConcept],
        min_fit_to_add: float = 70.0,
        default_definition: str = "Mathematical concept identified through automated analysis",
    ) -> int:
        """Add high-fit concepts, merging by name. Returns number of new/updated entries.
        
        If max_concepts is set and the library would exceed this limit after adding concepts,
        the lowest fit_score concepts will be evicted to maintain the limit.
        """
        if not concepts:
            return 0
        updated = 0
        name_to_pos = self._index()
        
        # Track new items to be added (not updates to existing items)
        new_items_to_add = []
        
        for c in concepts:
            if c.fit_score is None or float(c.fit_score) < float(min_fit_to_add):
                continue
            name = c.name
            if not name:
                continue
            key = self._norm(name)
            item = {
                "name": name,
                "definition": (c.metadata or {}).get("definition") or default_definition,
                "functions": list(c.functions or ()),
                "fit_score": c.fit_score,
            }
            if key in name_to_pos:
                pos = name_to_pos[key]
                # Merge functions; keep earlier definition but update fit_score
                prev = self._items[pos]
                prev_funcs = set(prev.get("functions", []) or [])
                prev_funcs.update(item["functions"])
                prev["functions"] = sorted(prev_funcs)
                # Update fit_score if new one is higher
                if item["fit_score"] and (not prev.get("fit_score") or item["fit_score"] > prev["fit_score"]):
                    prev["fit_score"] = item["fit_score"]
                self._items[pos] = prev
            else:
                new_items_to_add.append(item)
                updated += 1
        
        # Add new items
        self._items.extend(new_items_to_add)
        
        # Apply max_concepts limit if set
        if self._max_concepts is not None and len(self._items) > self._max_concepts:
            num_to_evict = len(self._items) - self._max_concepts
            self._evict_lowest_fit_concepts(num_to_evict)
        
        return updated
