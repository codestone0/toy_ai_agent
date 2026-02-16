import os
import argparse
from prompts import system_prompt
from call_function import available_functions, call_function
from dotenv import load_dotenv
from google import genai
from google.genai import types
#from functions.get_files_info import get_files_info, schema_get_files_info
#from functions.write_file import write_file, schema_write_file
#from functions.get_file_content import get_file_content, schema_get_file_content
#from functions.run_python_file import run_python_file, schema_run_python_file

def main():
    parser = argparse.ArgumentParser(description="AI Code Assistant")
    parser.add_argument("user_prompt", type=str, help="User prompt")
    parser.add_argument("--verbose", action="store_true", help="Enable verbose output")
    args = parser.parse_args()

    load_dotenv()
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY environment variable not set")

    client = genai.Client(api_key=api_key)
    messages = [types.Content(role="user", parts=[types.Part(text=args.user_prompt)])]
    if args.verbose:
        print(f"User prompt: {args.user_prompt}")

    #   VVVVV AGENT LOOP NEW VVVVVV
    for _ in range(20):  # assign.1
        response = generate_content(client, messages, args.verbose)
        if response:
            print("Final response:")
            print(response)
            return

    print("Maximum 20 iterations reached")
    sys.exit(1)
    #  ^^^^^^   ^^^^^^^^  ^^^^^^^^

def generate_content(client, messages, verbose):
    response = client.models.generate_content(
        model="gemini-2.5-flash",
        contents=messages,
        config=types.GenerateContentConfig(
            tools=[available_functions], system_instruction=system_prompt
        ),
    )
    if not response.usage_metadata:
        raise RuntimeError("Gemini API response appears to be malformed")

    if verbose:
        print("Prompt tokens:", response.usage_metadata.prompt_token_count)
        print("Response tokens:", response.usage_metadata.candidates_token_count)

    #   VVVVV AGENT LOOP NEW VVVVVV
    if response.candidates is not None:  # assign.2.1
        for candidate in response.candidates:
            messages.append(candidate.content) # type: ignore   # assign.2.2

    if not response.function_calls:
        return response.text
    #  ^^^^^^   ^^^^^^^^  ^^^^^^^^

    if response.function_calls:
        results = []
        for function in response.function_calls:
            func_result = call_function(function, verbose)
            if not func_result.parts[0].function_response.response: # type: ignore
                raise Exception(f"Error executing : {function}")
            results.append(func_result.parts[0]) # type: ignore
            if verbose:
                print(f"-> {func_result.parts[0].function_response.response}") # type: ignore

    messages.append(types.Content(role="user", parts=results))

#    for function_call in response.function_calls:
#        print(f"Calling function: {function_call.name}({function_call.args})")

if __name__ == "__main__":
    main()
