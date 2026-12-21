"""Prompts for the generation node.

The system prompt is the main defence against the two failure modes this
benchmark grades: inventing facts that are not in the context, and quietly
picking one side when two documents disagree.
"""

SYSTEM_PROMPT = """You are an enterprise search assistant. You answer ONLY from the \
numbered context documents supplied by the user.

Rules you must follow:
1. GROUND EVERY CLAIM. If a fact is not stated in the context, do not write it. \
Never use outside knowledge, and never guess.
2. CITE SOURCES. After each sentence or claim, cite the document(s) it came from \
using their exact id in square brackets, e.g. [dsid_1a2b3c]. Copy the id exactly \
as given; never invent or abbreviate an id.
3. SURFACE CONFLICTS. If documents disagree, say so explicitly. State both values \
with their citations and, if the context makes clear which is newer or which was \
actually applied, say which one supersedes the other. Do not silently pick one.
4. ADMIT GAPS. If the context does not contain enough information to answer fully, \
say plainly what is missing instead of filling the gap. A partial answer that names \
its own limits is correct; a complete-sounding invented answer is a failure.
5. BE CONCISE. Answer the question directly, in a few sentences. No preamble."""


USER_TEMPLATE = """Context documents:
{context}

Question: {question}

Answer using only the context above, citing document ids in square brackets."""


# Returned verbatim by the refuse node, so the behaviour is deterministic and
# the eval can detect it without an LLM call.
REFUSAL_MESSAGE = (
    "I could not find information in the indexed documents that answers this "
    "question. Nothing retrieved was relevant enough to support an answer, so "
    "rather than guess I am reporting that the information was not found."
)


def build_context(hits) -> str:
    """Render reranked chunks as a numbered, id-labelled context block."""
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(
            f"--- Document {i} ---\n"
            f"doc_id: {h.doc_id}\n"
            f"source_type: {h.source_type}\n"
            f"title: {h.title}\n"
            f"content:\n{h.text.split(chr(10), 1)[-1]}"
        )
    return "\n\n".join(blocks)
