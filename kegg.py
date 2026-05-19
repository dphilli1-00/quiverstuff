import base64
import json
import re
import xml.etree.ElementTree as ET
from typing import ClassVar

import chainlit as cl
import httpx

from src.tools.base import BaseTool
from src.utils.error_handler import handle_tool_errors
from src.utils.logger import logger

VALID_KEGG_DATABASES = {
    "pathway",
    "brite",
    "module",
    "ko",
    "genes",
    "vg",
    "vp",
    "ag",
    "genome",
    "ligand",
    "compound",
    "glycan",
    "reaction",
    "rclass",
    "enzyme",
    "network",
    "variant",
    "disease",
    "drug",
    "dgroup",
}


class KeggKeywordSearchTool(BaseTool):
    invoke_url: ClassVar[str] = "https://rest.kegg.jp/find/{database}/{keyword}"

    def __init__(self):
        self.name = "search_kegg_by_keyword"
        self.description = (
            "The KEGG Genomic Database is a comprehensive resource that integrates "
            "genomic, chemical, and functional information for a wide range of "
            "organisms. It helps researchers explore and visualize biological "
            "pathways, enabling deeper insights into gene functions, interactions, "
            "and metabolic processes. This tool allows you to search the databases in "
            "KEGG by a keyword. As a result, it returns a list of identifiers (id) "
            "and names/descriptors that match the search query / keyword. Therefore, "
            "if you don't have an id and you need to get detailed information about an "
            "entry, use this tool to search by a keyword in order to get the id."
        )
        self.parameters = {
            "database": {
                "type": "string",
                "description": (
                    "KEGG database to search. Must be one of: "
                    f"{', '.join(VALID_KEGG_DATABASES)}"
                ),
            },
            "keyword": {
                "type": "string",
                "description": "Keyword to search for in KEGG database.",
            },
        }
        self.required_params = list(self.parameters.keys())

    @cl.step(name="search_kegg_by_keyword", type="tool")
    async def execute(self, database: str, keyword: str) -> str:
        """Execute KEGG keyword search"""
        with handle_tool_errors(self.name):
            assert database in VALID_KEGG_DATABASES, "Invalid database name."
            logger.info(f"Searching KEGG {database} database for: {keyword}")
            results = await self._search(database, keyword)
            return json.dumps(results)

    async def _search(self, database: str, keyword: str) -> dict:
        """Make async API call to KEGG"""
        async with httpx.AsyncClient() as client:
            url = self.invoke_url.format(database=database, keyword=keyword)
            response = await client.get(url, timeout=30.0)
            response.raise_for_status()
            parsed = [
                re.split("\t", item)
                for item in re.split("\n", response.text.strip())
                if item
            ]
            output = [
                {"id": item[0], "entry": item[1]} for item in parsed if len(item) == 2
            ]
            return output


class KeggIdSearchTool(BaseTool):
    invoke_url: ClassVar[str] = "https://rest.kegg.jp/get/{id}"
    invoke_url_image: ClassVar[str] = "https://rest.kegg.jp/get/{id}/image"
    invoke_url_kgml: ClassVar[str] = "https://rest.kegg.jp/get/{id}/kgml"

    def __init__(self):
        self.name = "search_kegg_by_id"
        self.description = (
            "The KEGG Genomic Database is a comprehensive resource that integrates "
            "genomic, chemical, and functional information for a wide range of "
            "organisms. It helps researchers explore and visualize biological "
            "pathways, enabling deeper insights into gene functions, interactions, "
            "and metabolic processes. This tool allows you to search the databases in "
            "KEGG by an id. As a result, it returns detailed information about the "
            "entry that matches the search query / id. If you don't have an id, you "
            "can use the search_kegg_by_keyword tool to search by a keyword in order "
            "to get the id."
        )
        self.parameters = {
            "id": {
                "type": "string",
                "description": "ID to search for in KEGG database.",
            },
        }
        self.required_params = list(self.parameters.keys())
        self.allowed_kgml_attributes = {  # node -> allowed attributes
            "pathway": {"name", "org", "title"},
            "entry": {"id", "name", "type"},
            "graphics": {"name"},
            "relation": {"entry1", "entry2", "type"},
            "subtype": {"name", "value"},
            "component": {"id"},
        }

    @cl.step(name="search_kegg_by_id", type="tool")
    async def execute(self, id: str) -> str:
        """Execute KEGG id search"""
        with handle_tool_errors(self.name):
            logger.info(f"Searching KEGG database for ID: {id}")
            id = f"{id.split(':')[0].lower()}:{id.split(':')[1]}" if ":" in id else id
            results = await self._search(id)
            return json.dumps(results)

    async def _filter_kgml(self, content: str) -> str:
        root = ET.fromstring(content)

        def process_element(element):
            for attr in list(element.attrib.keys()):
                if attr not in self.allowed_kgml_attributes[element.tag]:
                    del element.attrib[attr]
            for child in element:
                process_element(child)

        process_element(root)
        return ET.tostring(root, encoding="unicode")

    async def _search(self, id: str) -> dict:
        """Make async API call to KEGG"""
        async with httpx.AsyncClient() as client:
            result = {"id": id}

            # Get the main content of the entry
            url = self.invoke_url.format(id=id)
            response = await client.get(url, timeout=30.0)
            response.raise_for_status()
            result["content"] = response.content.decode("utf-8")

            # Check if there is an image associated with the entry
            url = self.invoke_url_image.format(id=id)
            response = await client.get(url, timeout=30.0)
            if response.status_code == 200 and response.content:
                result["image"] = base64.b64encode(response.content).decode("utf-8")

            # Check if there is a KGML file associated with the entry
            url = self.invoke_url_kgml.format(id=id)
            response = await client.get(url, timeout=30.0)
            if response.status_code == 200 and response.content:
                result["kgml"] = await self._filter_kgml(
                    response.content.decode("utf-8")
                )

            return result
