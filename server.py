from mcp.server.fastmcp import FastMCP


mcp = FastMCP("simple-calculator")


@mcp.tool()
def add(a: float, b: float) -> float:
    """Add two numbers and return the result."""
    return a + b


@mcp.tool()
def multiply(a: float, b: float) -> float:
    """Multiply two numbers and return the result."""
    return a * b


@mcp.tool()
def multiply_many(numbers: list[float]) -> float:
    """Multiply multiple numbers and return the result."""
    result = 1.0
    for number in numbers:
        result *= number

    return result


if __name__ == "__main__":
    mcp.run()
