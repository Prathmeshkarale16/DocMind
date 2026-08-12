def build_context_with_citations(reranked_results):
    """
    Converts the top reranked documents into LLM context.
    Each chunk is numbered so the LLM can cite it as [1], [2], etc.
    """
    context_parts = []
    citation_map = {}
    
    for rank,(document,score) in enumerate(reranked_results,start=1):
        source = document.metadata.get('source')
        page = document.metadata.get('page')
        
        context_parts.append(
            f"[{rank}] {document.page_content}"
        )
        
        citation_map[rank] = {
            "source" : source,
            "page" : page,
            "reranker_score" : float(score)
        }
        
    context = "\n\n".join(context_parts)
        
    return context,citation_map
    
def print_citation_sources(citation_map):
    """Print the PDF source corresponding to every citation label."""

    print("\nCitation sources:")

    for citation_number, details in citation_map.items():
        print(
            f"[{citation_number}] "
            f"{details['source']} | "
            f"PDF page: {details['page']}"
        )