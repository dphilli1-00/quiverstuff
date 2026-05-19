import base64
import json
import re
import uuid
from pathlib import Path

import chainlit as cl
import pandas as pd
from chainlit.data import get_data_layer
from starlette.concurrency import run_in_threadpool

from src.agent.chatbot import Chatbot
from src.utils.logger import logger
from src.visualization.components import handle_tool_visualization

# CUSTOMIZE: Add your custom tool visualizations here
# Maps tool names to custom React component names for visualization
# Example: {"my_tool": "Render MyTool"}
VISUALIZER_KEYWORDS = {}

ACKNOWLEDGE_COT = (
    "Thank you for your reasoning. Now pick the correct tool to accomplish the task."
)


class Agent:
    """
    Main agent orchestrator that manages the agentic loop.

    The Agent class handles:
    - Tool execution in an iterative loop
    - Chain of thought reasoning (for Pro profile)
    - UI element creation and registration
    - Message history management
    - File storage and retrieval

    CUSTOMIZE: Extend this class with custom tool handlers and UI element creators
    for your specific use case. See the _create_visualization_ui_elements() and
    process_message() methods for customization points.
    """

    def __init__(self, model_id: str, max_iters: int) -> None:
        self.chatbot = Chatbot(model_id)
        self.max_iters = max_iters

    async def store_file(
        self,
        content: str | bytes,
        mime: str = "text/plain",
        overwrite: bool = True,
        extension: str = "json",
        filename: str | None = None,
    ) -> str:
        """Store content in data layer and return the object key"""
        if not filename:
            filename = f"{uuid.uuid4().hex}.{extension}"
        return await get_data_layer().store_file(
            filename=filename,
            data=content,
            mime=mime,
            overwrite=overwrite,
        )

    async def read_file(self, object_key: str, decode: bool = True) -> str | bytes:
        """Read file content"""
        return await get_data_layer().read_file(object_key=object_key, decode=decode)

    async def _get_file_element(self, object_key: str | Path, content: str) -> cl.File:
        """Create file element for visualization tools"""
        object_key = Path(object_key) if isinstance(object_key, str) else object_key
        return cl.File(name=object_key.name, content=content.encode("utf-8"))

    # CUSTOMIZE: Add custom visualization element creation methods here
    # Example pattern for creating custom UI elements for tool results
    async def _create_visualization_ui_elements(
        self, tool_name: str, content: dict | list[dict], object_key: str | None = None
    ) -> list[cl.CustomElement | cl.Image | cl.Text | cl.File]:
        """
        Create render elements for visualization tools.

        CUSTOMIZE: Add your own tool visualization logic here.
        This method demonstrates the pattern for creating custom visualizations.

        Example:
            if tool_name == "my_custom_tool":
                html = await run_in_threadpool(
                    handle_tool_visualization,
                    tool_name=tool_name,
                    tool_result=content
                )
                return [cl.CustomElement(name="My Visualization", props={"html": html})]
        """
        elements = []

        try:
            # CUSTOMIZE: Add your tool-specific visualization handlers
            # Example pattern:
            # if tool_name == "my_tool":
            #     html = await run_in_threadpool(
            #         handle_tool_visualization,
            #         tool_name=tool_name,
            #         tool_result=content
            #     )
            #     elements.append(
            #         cl.CustomElement(name="My Tool", props={"html": html}, display="side")
            #     )

            # Add file element if object_key is provided
            if object_key:
                elements.append(
                    await self._get_file_element(
                        object_key=object_key,
                        content=json.dumps(content),
                    )
                )
        except Exception as e:
            logger.error(f"Error creating render element: {str(e)}")

        return elements

    # CUSTOMIZE: Add custom table creation methods for your tools
    # Example pattern for creating tables from tool results:
    async def _create_custom_table(self, content: list[dict], name: str = "Results") -> cl.Dataframe:
        """
        Example method for creating a table from tool results.

        CUSTOMIZE: Replace with your own table creation logic.

        Args:
            content: List of dictionaries containing table data
            name: Display name for the table

        Returns:
            Chainlit Dataframe element
        """
        df = pd.DataFrame(content)
        return cl.Dataframe(
            data=df,
            name=name,
            display_link_as_text=True,
        )
    
    async def _create_kegg_keyword_search_table(
        self, content: list[dict]
    ) -> cl.Dataframe:
        df = pd.DataFrame(
            [
                {
                    "id": entry["id"],
                    "entry": entry["entry"],
                }
                for entry in content
            ]
        )
        return cl.Dataframe(
            data=df,
            name="KEGG Search Results",
            display_link_as_text=True,
            link_columns=["entry"],
        )
    
    async def _create_uniprot_table(self, content: list[dict]) -> cl.Dataframe:
        """Creates a Chainlit table message from UniProt entries"""
        df = pd.DataFrame(
            [
                {
                    "Organism": entry["organism"],
                    "UniProt ID": entry["uniprot_id"],
                    "Sequence Length": entry["sequence_length"],
                    "Sequence": entry["truncated_sequence"],
                    "UniProt Entry": entry["uniprot_entry_link"],
                }
                for entry in content["results"]
            ]
        )
        return cl.Dataframe(
            data=df,
            name="UniProt Results",
            display_link_as_text=True,
            link_columns=["UniProt Entry"],
        )

    async def _get_plain_text(
        self,
        content: str,
        title: str = "",
        trim_long_words: bool = False,
        max_word_len: int = 30,
    ) -> cl.Text:
        """Get plan text element for tool results"""
        content = (
            content
            if not trim_long_words
            else re.sub(
                r"\b\w{%d,}\b" % max_word_len,
                lambda match: (
                    f"{match.group()[:max_word_len//2]}…"
                    f"{match.group()[-max_word_len//2:]}"
                ),
                content,
            )
        )
        return cl.Text(
            name=title,
            content=content,
            display="inline",
            display_link_as_text=True,
        )

    async def _get_image_element(self, content: str, title: str = "") -> cl.Image:
        """Create image element for visualization tools"""
        content_bytes = base64.b64decode(content.encode("utf-8"))
        return cl.Image(name=title, content=content_bytes, display="inline")

    # CUSTOMIZE: Add preprocessing for your custom tools' arguments
    async def _preprocess_tool_args(self, tool_name: str, tool_args: dict) -> dict:
        """
        Preprocess tool arguments before execution.

        CUSTOMIZE: Add your own preprocessing logic for specific tools.
        For example, loading files from storage or transforming parameters.

        Example:
            if tool_name == "my_tool_with_file":
                tool_args["file_content"] = json.loads(
                    await get_data_layer().read_file(object_key=tool_args["file_path"])
                )
        """
        return tool_args

    async def _pad_dummy_assistant_message(
        self, messages: list[cl.Message]
    ) -> list[cl.Message]:
        """Pad the messages with a dummy message to maintain the conversation flow"""
        if messages[-1].type == "user_message":
            messages.append(
                cl.Message(content="Ignore this message.", type="assistant_message")
            )
        return messages

    async def _filter_cot_messages(
        self, messages: list[cl.Message]
    ) -> list[cl.Message]:
        """Filter out the COT and the message before it from the messages list"""
        filtered_messages = []
        i = 0
        while i < len(messages):
            if (
                i + 1 < len(messages)
                and messages[i + 1].type == "user_message"
                and messages[i + 1].content == ACKNOWLEDGE_COT
            ):
                i += 2
            else:
                filtered_messages.append(messages[i])
                i += 1
        return filtered_messages

    async def _register_element(self, tool_name: str, element, element_registry: dict):
        """Registers an element, replacing any existing element of the same type from
        the same tool"""
        if isinstance(element, list):
            for idx, elem in enumerate(element):
                element_type = type(elem).__name__
                key = (f"{tool_name}_{idx}", element_type)
                element_registry[key] = elem
        else:
            element_type = type(element).__name__
            key = (tool_name, element_type)
            element_registry[key] = element

    async def process_message(self, message: cl.Message) -> cl.Message:
        is_pro = cl.user_session.get("chat_profile").lower() == "pro"
        messages = cl.user_session.get("messages")
        messages.append(message)

        visualizers = []
        full_chain_of_thought = []
        element_registry = {}

        for i in range(self.max_iters):
            try:
                logger.info(f"[Iteration {i + 1}/{self.max_iters}]")

                if is_pro:
                    # Get Chain of Thought
                    logger.info("Obtaining Chain of Thought")
                    response = await self.chatbot.get_response(
                        messages, is_thinking=True
                    )
                    tool_name, tool_args = response
                    assert tool_name == "think"
                    chain_of_thought = tool_args["chain_of_thought"]
                    messages.extend(
                        [
                            cl.Message(
                                content=chain_of_thought,
                                type="assistant_message",
                            ),
                            cl.Message(
                                content=ACKNOWLEDGE_COT,
                                type="user_message",
                            ),
                        ]
                    )

                # Get tool response
                response = await self.chatbot.get_response(messages)
                tool_name, tool_args = response
                tool_args = await self._preprocess_tool_args(tool_name, tool_args)
                logger.info(f"Executing tool {tool_name}")

                tool_result = json.loads(
                    await self.chatbot.execute_tool(tool_name, tool_args)
                )

                # If it's `respond_message` tool, return the final message to the user
                if tool_name == "respond_message":
                    # Add full Chain of Thought as a UI component to the answer
                    if is_pro and full_chain_of_thought:
                        element = await self._get_plain_text(
                            content="\n\n***\n".join(full_chain_of_thought),
                            title="Chain of Thought",
                            trim_long_words=True,
                        )
                        await self._register_element("think", element, element_registry)
                    message_content = tool_result
                    if visualizers:
                        message_content += "\n" + "\n".join(visualizers)
                    final_message = cl.Message(
                        content=message_content,
                        type="assistant_message",
                        elements=list(element_registry.values()),
                    )
                    messages.append(final_message)
                    messages = await self._filter_cot_messages(messages)
                    cl.user_session.set("messages", messages)
                    return final_message

                # Otherwise, it is a standard tool execution
                if is_pro:
                    full_chain_of_thought.append(chain_of_thought)

                messages.extend(
                    [
                        cl.Message(
                            content=(
                                "To resolve the user's query, I will use the tool "
                                f"{tool_name} with arguments {tool_args}"
                            ),
                            type="assistant_message",
                        ),
                        cl.Message(content=tool_result, type="user_message"),
                    ]
                )

                # CUSTOMIZE: Add tool-dependent UI elements here
                # This section demonstrates how to create custom UI elements for different tools

                # CUSTOMIZE: Add handlers for your custom tools
                # Example patterns:

                # For tools with tabular results:
                # if tool_name == "my_search_tool":
                #     element = await self._create_custom_table(
                #         content=tool_result,
                #         name="Search Results"
                #     )
                #     await self._register_element(tool_name, element, element_registry)

                # For tools with visualization results:
                # if tool_name == "my_viz_tool":
                #     object_key = await self.store_file(
                #         content=json.dumps(tool_result),
                #         extension="json"
                #     )
                #     vis_elements = await self._create_visualization_ui_elements(
                #         tool_name=tool_name,
                #         content=tool_result,
                #         object_key=object_key,
                #     )
                #     for idx, element in enumerate(vis_elements):
                #         await self._register_element(
                #             f"{tool_name}_{idx}", element, element_registry
                #         )
                #     # Optionally update the message to reference the stored file
                #     messages[-1].content = (
                #         f"Results from {tool_name} stored at: {object_key}"
                #     )

                # For tools that return images:
                # if isinstance(tool_result, dict) and "image" in tool_result:
                #     image_element = await self._get_image_element(
                #         content=tool_result["image"],
                #         title="Result Image"
                #     )
                #     await self._register_element(tool_name, image_element, element_registry)

                # Track visualizers for final message
                if tool_name in VISUALIZER_KEYWORDS:
                    visualizers.append(VISUALIZER_KEYWORDS[tool_name])

            except Exception as e:
                logger.error(f"Error in message processing: {str(e)}", exc_info=True)
                messages = await self._pad_dummy_assistant_message(messages)
                messages.append(
                    cl.Message(
                        content=f"The following error ocurred:\n{str(e)}",
                        type="user_message",
                    )
                )

        # All iterations are exhausted, the agent failed to complete the task
        messages = await self._pad_dummy_assistant_message(messages)
        messages.extend(
            [
                cl.Message(
                    content=(
                        "You have exhausted all available iterations. You failed to "
                        "successfully process the following user's query:\n"
                        f"{message.content}"
                    ),
                    type="user_message",
                ),
                cl.Message(
                    content=(
                        "I understand. Next time, I will try a different approach to "
                        "successfully resolve the user's query."
                    ),
                    type="assistant_message",
                ),
            ]
        )
        messages = await self._filter_cot_messages(messages)
        cl.user_session.set("messages", messages)
        return cl.Message(
            content=(
                "I am unable to process your query. Can you please rephrase it and "
                "try again?"
            )
        )
