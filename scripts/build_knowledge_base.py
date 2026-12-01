import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from dairyfusion.knowledge import DefectRetriever

if __name__ == "__main__":
    retriever = DefectRetriever()
    print("Knowledge base ready.")
    print("Backend:", retriever.backend)
    print(retriever.backend_note)
    print("Documents:", len(retriever.documents))
    for item in retriever.retrieve("foreign plastic fragment in yoghurt cup", top_k=3):
        print(f"- {item['name']} ({item.get('retrieval_score', 0):.3f})")
