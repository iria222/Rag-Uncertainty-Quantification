"""
This module provides functions for extracting numeric inline citations from text and formatting source labels
for retrieved context chunks
"""

import re


def get_references(answer: str, retrieved_chunks: list[dict]) -> str | None:
    """Creates a references section for the answer based on the retrieved chunks.
    The citation numbers must correspond to the order in which retrieved_chunks were provided to the generator.

    Args:
        answer (str): generated answer
        retrieved_chunks (list[dict]): retrieved chunks

    Returns:
        str: references section, or None if no references were found
    """
    
    
    citation_ids = extract_numeric_inline_references(answer)
    
    references = []
    
    for citation_id in citation_ids:
        index = int(citation_id) - 1
        
        if not 0 <= index < len(retrieved_chunks):
            continue
        
        chunk = retrieved_chunks[index]
        
        reference = (
            f"[{citation_id}] "
            f"Archivo: {chunk['source']}, "
            f"Pág. {chunk['page']}" 
        )
        
        references.append(reference)
    if not references:
        return None
    references_section = "\n\nReferencias:\n" + "\n".join(references)
    return references_section

def extract_numeric_inline_references(answer):
    # Find citation identifiers ([1], [2]...)
    citation_ids = []
    for group in re.findall(r"\[(\d+(?:\s*,\s*\d+)*)\]", answer):
        citation_ids += re.findall(r"\d+", group)
    citation_ids = list(dict.fromkeys(citation_ids))
    return citation_ids
    

def format_context_label(chunk: dict, index:int) -> str:
    """Build the source label added before a retrieved context chunk."""

    page = chunk.get("page")
    if page is None:
        return f"[{index}] Archivo: {chunk['source']}"
    return f"[{index}] Archivo: {chunk['source']}; Pág: {page}"

