from agents.nlp_sql_agent import NLPSQLAgent

nlp = NLPSQLAgent(clean_folder="clean_dataset")

while True:
    q = input("\nYou: ")
    if q.lower() == "exit":
        break

    out = nlp.ask(q)

    if out["result"] is not None:
        print("\nResult:")
        print(out["result"])
    else:
        print("\n[ERROR]: No SQL generated")
