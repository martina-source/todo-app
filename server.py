import os
import copy
import time
from flask import Flask, request, jsonify, send_file
import anthropic

app = Flask(__name__)

TOOLS = [
    {
        "name": "add_task",
        "description": "Add a new task to the user's todo list",
        "input_schema": {
            "type": "object",
            "properties": {
                "text": {"type": "string", "description": "The task text to add"}
            },
            "required": ["text"]
        }
    },
    {
        "name": "complete_task",
        "description": "Mark a task as completed by its numeric ID",
        "input_schema": {
            "type": "object",
            "properties": {
                "id": {"type": "number", "description": "The numeric ID of the task"}
            },
            "required": ["id"]
        }
    },
    {
        "name": "delete_task",
        "description": "Delete a task from the list by its numeric ID",
        "input_schema": {
            "type": "object",
            "properties": {
                "id": {"type": "number", "description": "The numeric ID of the task"}
            },
            "required": ["id"]
        }
    },
    {
        "name": "clear_completed",
        "description": "Remove all completed tasks from the list",
        "input_schema": {
            "type": "object",
            "properties": {},
            "required": []
        }
    }
]


def execute_tool(name, tool_input, tasks):
    """Execute a tool. Returns (result_string, action_dict_or_None)."""
    if name == "add_task":
        text = tool_input.get("text", "").strip()
        if not text:
            return "Error: task text is empty", None
        new_id = int(time.time() * 1000)
        new_task = {"id": new_id, "text": text, "done": False}
        tasks.insert(0, new_task)
        return f"Added: '{text}'", {"type": "add_task", "task": new_task}

    elif name == "complete_task":
        tid = tool_input.get("id")
        for t in tasks:
            if t["id"] == tid:
                t["done"] = True
                return f"Completed: '{t['text']}'", {"type": "complete_task", "id": tid}
        return f"No task with id {tid}", None

    elif name == "delete_task":
        tid = tool_input.get("id")
        for i, t in enumerate(tasks):
            if t["id"] == tid:
                removed = tasks.pop(i)
                return f"Deleted: '{removed['text']}'", {"type": "delete_task", "id": tid}
        return f"No task with id {tid}", None

    elif name == "clear_completed":
        count = sum(1 for t in tasks if t["done"])
        tasks[:] = [t for t in tasks if not t["done"]]
        return f"Cleared {count} completed task(s)", {"type": "clear_completed"}

    return f"Unknown tool: {name}", None


def blocks_to_dicts(content_blocks):
    """Convert SDK content block objects to plain dicts for the messages array."""
    result = []
    for b in content_blocks:
        if b.type == "text":
            result.append({"type": "text", "text": b.text})
        elif b.type == "tool_use":
            result.append({"type": "tool_use", "id": b.id, "name": b.name, "input": b.input})
    return result


@app.route("/")
def index():
    return send_file("index.html")


@app.route("/api/chat", methods=["POST"])
def chat():
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        return jsonify({"error": "ANTHROPIC_API_KEY environment variable is not set."}), 500

    client = anthropic.Anthropic(api_key=api_key)
    data = request.get_json()
    messages = data.get("messages", [])
    tasks = data.get("tasks", [])

    working_tasks = copy.deepcopy(tasks)

    if working_tasks:
        lines = "\n".join(
            f"  {'[done]' if t['done'] else '[todo]'} id:{t['id']} — {t['text']}"
            for t in working_tasks
        )
        task_context = f"Current tasks:\n{lines}"
    else:
        task_context = "The task list is currently empty."

    system = f"""You are a friendly, concise task assistant embedded in a todo app.

{task_context}

Use the tools to add, complete, delete, or clear tasks when the user asks. Be brief and helpful."""

    api_messages = list(messages)
    actions = []

    for _ in range(8):  # max tool-use rounds
        response = client.messages.create(
            model="claude-opus-4-6",
            max_tokens=1024,
            system=system,
            tools=TOOLS,
            messages=api_messages
        )

        tool_results = []
        for block in response.content:
            if block.type == "tool_use":
                result_str, action = execute_tool(block.name, block.input, working_tasks)
                if action:
                    actions.append(action)
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": result_str
                })

        if response.stop_reason == "end_turn":
            reply = "".join(b.text for b in response.content if b.type == "text")
            return jsonify({"reply": reply, "actions": actions})

        # Continue loop with tool results
        api_messages.append({"role": "assistant", "content": blocks_to_dicts(response.content)})
        api_messages.append({"role": "user", "content": tool_results})

    return jsonify({"reply": "Done!", "actions": actions})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"\n  Todo app  →  http://localhost:{port}")
    print("  Requires: ANTHROPIC_API_KEY env variable\n")
    app.run(debug=False, host="0.0.0.0", port=port)
