"""Ask a question from the terminal.

    python cli.py "What is the revenue by category?"
"""
import sys
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
load_dotenv(ROOT / ".env")

from sqlagent import Database, GeminiLLM, SQLAgent  # noqa: E402


def main():
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    r = SQLAgent(GeminiLLM(), Database(ROOT / "data" / "retail.db")).ask(" ".join(sys.argv[1:]))
    print(f"\nSQL ({r.get('attempts')} attempt(s), {r.get('latency_s')} s, engine={r.get('engine')}):\n{r.get('sql')}\n")
    cols = r.get("columns", [])
    if cols:
        print(" | ".join(cols))
        for row in r.get("rows", [])[:20]:
            print(" | ".join(str(v) for v in row))
    print(f"\nAnswer: {r.get('answer')}")


if __name__ == "__main__":
    main()
