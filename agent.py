import argparse
import asyncio
import json
import re
import sys

import torch
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = "Qwen/Qwen2.5-0.5B-Instruct"


def load_model():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        torch_dtype="auto",
    )

    if torch.cuda.is_available():
        model = model.to("cuda")

    return tokenizer, model


def generate_text(tokenizer, model, messages, max_new_tokens=256):
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    generated_ids = model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    response_ids = generated_ids[0][len(inputs.input_ids[0]) :]

    return tokenizer.decode(response_ids, skip_special_tokens=True).strip()


def extract_json(text):
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"Model did not return JSON: {text}")

    return json.loads(match.group(0))


def format_tool_result(result):
    if not result.content:
        return ""

    parts = []
    for item in result.content:
        text = getattr(item, "text", None)
        parts.append(text if text is not None else str(item))

    return "\n".join(parts)


def build_tool_prompt(user_prompt, tools):
    tool_lines = []
    for tool in tools:
        tool_lines.append(f"- {tool.name}: {tool.description}")

    return f"""
首先你要对用户问的问题做判断：是否包含计算相关内容。

如果不包含任何计算，则直接返回你的回答。格式为：{{"answer": "你的回答"}}

如果涉及任何的数量计算时，就一定需要调用工具：
{chr(10).join(tool_lines)}
用户如果要求两数相加，必须调用 add 工具。
用户如果要求两数相乘，必须调用 multiply 工具。
用户如果要求三个或三个以上数字连乘，必须调用 multiply_many 工具。
不要自己心算，不要直接给计算结果。

你只能返回 JSON，不要返回 Markdown，不要返回解释。

如果需要调用工具，返回：
{{"tool": "add", "arguments": {{"a": 1, "b": 2}}}}

或者：
{{"tool": "multiply", "arguments": {{"a": 3, "b": 4}}}}

或者：
{{"tool": "multiply_many", "arguments": {{"numbers": [2, 3, 4]}}}}

例如用户问“二乘二是多少”，你必须返回：
{{"tool": "multiply", "arguments": {{"a": 2, "b": 2}}}}

例如用户问“2x3x4是多少”，你必须返回：
{{"tool": "multiply_many", "arguments": {{"numbers": [2, 3, 4]}}}}

用户问题：{user_prompt}
""".strip()


def build_final_answer_prompt(user_prompt, tool_name, arguments, tool_result_text):
    return f"""
请根据工具调用结果，回答用户的原始问题。

原始问题：
{user_prompt}

已调用工具：
{tool_name}

工具参数：
{json.dumps(arguments, ensure_ascii=False)}

工具结果：
{tool_result_text}

要求：
直接用自然语言给出最终答案，并说出你调用的工具和参数。
""".strip()


async def run_agent(user_prompt):
    #启动mcp server
    server_params = StdioServerParameters(
        command=sys.executable,
        args=["server.py"],
    )

    async with stdio_client(server_params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            await session.initialize()

            #获取可用工具列表
            tools_response = await session.list_tools()

            tokenizer, model = load_model()

            #构建用户prompt+工具选择提示的组合
            decision_prompt = build_tool_prompt(user_prompt, tools_response.tools)

            #使用模型生成工具选择决策
            decision_text = generate_text(
                tokenizer,
                model,
                [{"role": "user", "content": decision_prompt}],
            )

            #解析大模型回答，筛选出工具调用和直接回答的决策
            decision = extract_json(decision_text)

            #如果模型决定直接回答，直接返回
            if "answer" in decision:
                return decision["answer"]

            #否则，调用工具，再把工具结果交回模型生成最终回答
            tool_name = decision["tool"]
            arguments = decision["arguments"]
            tool_result = await session.call_tool(tool_name, arguments)
            tool_result_text = format_tool_result(tool_result)
            print(f"工具名称：{tool_name}")
            print(f"工具参数：{arguments}")
            print(f"工具结果：{tool_result_text}")

            final_answer = generate_text(
                tokenizer,
                model,
                [
                    {
                        "role": "user",
                        "content": build_final_answer_prompt(
                            user_prompt,
                            tool_name,
                            arguments,
                            tool_result_text,
                        ),
                    },
                ],
            )

            return final_answer


def main():
    parser = argparse.ArgumentParser(description="Simple Qwen agent with MCP tools.")
    parser.add_argument("prompt", nargs="?", help="User question.")
    args = parser.parse_args()

    user_prompt = args.prompt or input("请输入问题：")
    print(asyncio.run(run_agent(user_prompt)))


if __name__ == "__main__":
    main()
