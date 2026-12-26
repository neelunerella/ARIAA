from core.ariaa import ARIAA

def main():
    ariaa = ARIAA()
    print("ARIAA - Automated Reasoning Intelligent Agent Assistant")
    print("Type 'exit', 'quit', or 'bye' to stop.")
    while True:
        user_input = input("You: ")
        if user_input.lower() in ["exit", "quit", "bye"]:
            print("Exiting ARIAA. Goodbye!")
            break
        if not user_input:
            continue
        try:
            ariaa.process_input(user_input)
        except Exception as e:
            print(f"An error occurred: {e}")
            
if __name__ == "__main__":
    main()