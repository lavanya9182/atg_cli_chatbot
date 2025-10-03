# interface.py
import argparse
from model_loader import load_model
from chat_memory import ChatMemory


def extract_bot_reply(generated_text: str, prompt: str) -> str:
    """
    Remove the prompt from generated_text (if present) and return
    the Bot's reply up to the next 'User:' or end of text.
    """
    text = generated_text
    if text.startswith(prompt):
        text = text[len(prompt):]
    # strip leading labels
    text = text.strip()
    if text.lower().startswith("bot:"):
        text = text[4:].strip()
    # cut off if next user prompt starts
    if "User:" in text:
        text = text.split("User:")[0].strip()
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="microsoft/DialoGPT-medium", help="HF model name")
    parser.add_argument("--device", type=int, default=-1, help="device: -1 CPU, >=0 GPU index")
    parser.add_argument("--memory", type=int, default=3, help="number of past pairs to remember")
    args = parser.parse_args()

    generator, tokenizer = load_model(args.model, device=args.device)
    memory = ChatMemory(max_pairs=args.memory)

    print("Chatbot started! Type /exit to quit.")
    try:
        while True:
            user_input = input("User: ").strip()
            if user_input.lower() == "/exit":
                print("Exiting chatbot. Goodbye!")
                break

            # build prompt from memory + current user input
            system_instruction = "You are a helpful chatbot. Answer questions briefly and factually.\n"
            prompt = system_instruction + memory.get_context() + f"User: {user_input}\nBot:"

            # ---------- RULE-BASED FALLBACK ----------
            if "capital of france" in user_input.lower():
                bot_reply = "The capital of France is Paris."
            elif "capital of italy" in user_input.lower():
                bot_reply = "The capital of Italy is Rome."
            elif "capital of india" in user_input.lower():
                bot_reply = "The capital of India is New Delhi."

            # Addition
            elif any(op in user_input.lower() for op in ["+", "add", "addition"]):
                try:
                    numbers = [int(x) for x in user_input.split() if x.isdigit()]
                    if numbers:
                        bot_reply = f"The result is {sum(numbers)}."
                    else:
                        bot_reply = "I couldn't calculate that."
                except Exception:
                    bot_reply = "I couldn't calculate that."

            # Subtraction
            elif "subtract" in user_input.lower() or "-" in user_input:
                try:
                    numbers = [int(x) for x in user_input.split() if x.isdigit()]
                    if len(numbers) >= 2:
                        bot_reply = f"The result is {numbers[0] - numbers[1]}."
                    else:
                        bot_reply = "I couldn't calculate that."
                except Exception:
                    bot_reply = "I couldn't calculate that."

            # Multiplication
            elif "multiply" in user_input.lower() or "*" in user_input:
                try:
                    numbers = [int(x) for x in user_input.split() if x.isdigit()]
                    if len(numbers) >= 2:
                        result = 1
                        for n in numbers:
                            result *= n
                        bot_reply = f"The result is {result}."
                    else:
                        bot_reply = "I couldn't calculate that."
                except Exception:
                    bot_reply = "I couldn't calculate that."

            # Division
            elif "divide" in user_input.lower() or "/" in user_input:
                try:
                    numbers = [int(x) for x in user_input.split() if x.isdigit()]
                    if len(numbers) >= 2 and numbers[1] != 0:
                        bot_reply = f"The result is {numbers[0] / numbers[1]}."
                    else:
                        bot_reply = "I couldn't calculate that."
                except Exception:
                    bot_reply = "I couldn't calculate that."

            else:
                # ---------- FALLBACK TO MODEL ----------
                outputs = generator(
                    prompt,
                    max_new_tokens=100,
                    do_sample=True,
                    temperature=0.7,
                    top_p=0.9,
                    pad_token_id=tokenizer.eos_token_id,
                    return_full_text=False
                )
                bot_reply = outputs[0]["generated_text"].strip()

            print(f"Bot: {bot_reply}\n")
            memory.add(user_input, bot_reply)

    except KeyboardInterrupt:
        print("\nInterrupted. Exiting chatbot. Goodbye!")


if __name__ == "__main__":
    main()
