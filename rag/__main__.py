import sys


def main():
    if len(sys.argv) < 2 or sys.argv[1] not in ("ingest", "query"):
        print("Usage: python -m rag [ingest|query]")
        print()
        print("Commands:")
        print("  ingest  Scan documents, extract text, chunk, and embed")
        print("  query   Interactive Q&A with your research papers")
        sys.exit(1)

    command = sys.argv[1]

    if command == "ingest":
        from rag.ingest import run_ingest
        run_ingest()
    elif command == "query":
        from rag.query import run_query
        run_query()


if __name__ == "__main__":
    main()
