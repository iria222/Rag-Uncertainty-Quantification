"""Abstention decision through retrieval and generation thresholds"""

from rag_uncertainty.core.generation import generate_answer
from rag_uncertainty.config import T_G, T_G_METRIC, T_R, T_R_METRIC, ABSTENTION_MESSAGE

def get_metric(signals: dict, path: str):
    """Access nested metric from a dotted path (a.b.c)"""
    value = signals
    for key in path.split("."):
        if value is None:
            return None
        value = value[key]
    return value

def passes_threshold(signals: dict, path: str, threshold: float | None) -> bool:
    """True if metric passess threshold (<= for entropy metrics, >= otherwhise)"""
    if threshold is None:
        return True
    value = get_metric(signals, path)
    if value is None:
        return False
    if "entropy" in path.split(".")[-1].lower():
        return value <= threshold
    return value >= threshold

def skipped_generation() -> dict:
    return {
        "answer": ABSTENTION_MESSAGE,
        "raw_answer": "",
        "references": None,
        "empty_answer": False,
        "model_abstained": False,
        "truncated": False,
        "load_time": 0.0,
        "generation_time": 0.0,
        "eval_time": 0.0,
        "uncertainty_time": 0.0,
        "uncertainty_metrics": None,
        "p_true": None,
        "mass_ab": None,
    }
    
def escalate(question: str, chunks: list[dict]) -> tuple[str | None, dict | None]:
    """Sends the query to the escalation model. Not implemented yet.

    Returns:
        (outcome, response). Outcome:
            None        -> no escalation model configured
            "answered"  -> answer accepted; response = {"answer": ..., "references": ...}
            "abstained" -> the escalation model abstained
            "rejected"  -> its answer did not pass the threshold
            "error"     -> API error or timeout
        response is None unless outcome is "answered".
    """
    # TODO: Implementar escalado mediante API compatible con OpenAI
    # Añadir a config.py ESCALATION_BASE_URL, ESCALATION_MODEL_NAME y API key (leida de variable de entorno)
    # Sin modelo: (None, None)
    # Enviar pregunta, fragmentos y mismo prompt de generación que modelo local (importar SYSTEM_PROMPT, USER_PROMPT_TEMPLATE y build_context_for_prompt)
    # Reutilizar también is_abstention, has_answer_body y get_references con su respuesta
    # Si el modelo se abstiene: ("abstained", None)
    # Si no alcanza el umbral: ("rejected", None)
    # Capturar errores y timeouts de API: ("error", None)
    return None, None

def generate_with_thresholds(question: str, chunks: list[dict], retrieval_assessment: dict, build_signals):
    """Applies T_R and T_G"""
    reason = None
    retrieval_signals = {"retrieval_metrics": retrieval_assessment["metrics"]}
    
    if passes_threshold(retrieval_signals, T_R_METRIC, T_R):
        generated = generate_answer(question, chunks)
    else:
        generated = skipped_generation()
        reason = "retrieval"
    
    signals = build_signals(generated, retrieval_assessment)
    
    if reason is None:
        if generated["model_abstained"]:
            reason = "model"
        elif not passes_threshold(signals, T_G_METRIC, T_G):
            reason = "generation"
    
    outcome = None
    if reason in ("generation", "model") and chunks:
        outcome, response = escalate(question, chunks)
        if outcome == "answered":
            # raw_answer and signals are from the local model
            generated = {**generated, **response, "escalated": True}
            reason = None
    
    if reason is not None:
        generated = {**generated, "answer": ABSTENTION_MESSAGE, "references": None}
    generated["escalation_outcome"] = outcome
    return generated, signals, reason