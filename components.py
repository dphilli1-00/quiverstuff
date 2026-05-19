"""
Simple visualization components example.

This module demonstrates how to create custom visualizations for tool outputs.
The pattern shown here can be extended for domain-specific visualizations.

CUSTOMIZE: Replace these example functions with your own visualization logic.
"""

import io
from typing import Optional

import matplotlib.pyplot as plt

from src.utils.logger import logger


def handle_tool_visualization(
    tool_name: str,
    tool_result: dict,
) -> Optional[str]:
    """
    Central dispatcher for tool visualizations.

    This function determines which visualization to create based on the tool name
    and delegates to the appropriate visualization function.

    Args:
        tool_name: Name of the tool that produced the result
        tool_result: The result data from the tool execution

    Returns:
        HTML string for rendering, or None if no visualization is needed

    CUSTOMIZE: Add your own tool visualization handlers here
    """

    # CUSTOMIZE: Add more tool-specific visualization handlers
    # Example pattern:
    # if tool_name == "my_custom_tool":
    #     return create_custom_visualization(tool_result)

    return None


def create_chart_visualization(data: dict) -> str:
    """
    Example: Create a simple chart visualization using matplotlib.

    This demonstrates how to create an HTML visualization from tool output data.

    Args:
        data: Dictionary containing chart data (e.g., {"x": [...], "y": [...]})

    Returns:
        HTML string containing the chart as a base64-encoded image

    CUSTOMIZE: Replace with your own chart/visualization logic
    """
    try:
        fig, ax = plt.subplots(figsize=(8, 6))

        # Example: Simple line plot
        x = data.get("x", [])
        y = data.get("y", [])
        ax.plot(x, y)
        ax.set_xlabel("X axis")
        ax.set_ylabel("Y axis")
        ax.set_title("Example Chart")

        # Convert to HTML-embeddable format
        buffer = io.BytesIO()
        plt.savefig(buffer, format='png', bbox_inches='tight')
        plt.close(fig)
        buffer.seek(0)

        # Return as base64-encoded image in HTML
        import base64
        img_base64 = base64.b64encode(buffer.getvalue()).decode()
        html = f'<img src="data:image/png;base64,{img_base64}" style="max-width: 100%;" />'

        return html

    except Exception as e:
        logger.error(f"Failed to create chart visualization: {str(e)}")
        return None


# CUSTOMIZE: Add more visualization helper functions as needed
# Examples:
# - create_table_visualization(data) -> str
# - create_3d_visualization(data) -> str
# - create_interactive_plot(data) -> str
