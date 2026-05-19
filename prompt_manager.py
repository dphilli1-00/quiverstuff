import os
from pathlib import Path

from jinja2 import Environment, FileSystemLoader


class PromptManager:
    def __init__(self, prompt_path: str | Path = "./src/prompts") -> None:
        self.env = Environment(loader=FileSystemLoader(prompt_path))
        self.prompts = {}
        for filename in os.listdir(prompt_path):
            self.prompts[filename] = self.env.get_template(filename)

    def get_prompt(self, prompt_name: str, **kwargs) -> str:
        return self.prompts[prompt_name].render(**kwargs).strip()
