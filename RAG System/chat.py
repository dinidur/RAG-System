"""
Interactive CLI chat for the AL Chemistry RAG system.
Run: python chat.py
"""

from rich.console import Console
from rich.markdown import Markdown
from rich.panel import Panel
from rich.prompt import Prompt

from rag import ask_stream

console = Console()


def main():
    console.print(Panel.fit(
        "[bold cyan]AL Chemistry RAG[/bold cyan]\n"
        "Ask questions about your chemistry textbook.\n"
        "Type [bold]exit[/bold] or [bold]quit[/bold] to stop.",
        border_style="cyan"
    ))

    while True:
        try:
            question = Prompt.ask("\n[bold green]You[/bold green]").strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            console.print("[dim]Goodbye![/dim]")
            break

        console.print("\n[bold magenta]Claude[/bold magenta]")
        answer_parts = []
        try:
            for token in ask_stream(question):
                console.print(token, end="", highlight=False)
                answer_parts.append(token)
        except Exception as e:
            console.print(f"\n[red]Error:[/red] {e}")
        console.print()  # newline after streamed answer


if __name__ == "__main__":
    main()
