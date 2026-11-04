import sys
sys.path.insert(0, 'backend')
# pyrefly: ignore[missing-import]
from app.retrieval.vector_store import DEFAULT_MEDICAL_CORPUS

print("Total corpus chunks:", len(DEFAULT_MEDICAL_CORPUS))
for i, c in enumerate(DEFAULT_MEDICAL_CORPUS):
    print(f"{i+1}. Publisher: {c.get('publisher')}")
    print(f"   Identifier: {c.get('source_identifier')}")
    print(f"   Title: {c.get('document_title')}")
    print(f"   Section: {c.get('section')}")
    print("-" * 50)

