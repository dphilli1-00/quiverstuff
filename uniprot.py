from typing import ClassVar, List, Optional

import chainlit as cl
import httpx
import asyncio

from src.models.uniprot.simplified import UniProtSearchResults, UniProtSimplified, UniProtIDMappingResults
from src.tools.base import BaseTool
from src.utils.error_handler import handle_tool_errors
from src.utils.logger import logger


class UniProtNameSearchTool(BaseTool):
    invoke_url: ClassVar[str] = "https://rest.uniprot.org/uniprotkb/search"

    def __init__(self):
        self.name = "search_uniprot_by_name"
        self.description = (
            "Search UniProt database by protein name. Returns protein information "
            "including sequence, organism, and UniProt ID."
        )
        self.parameters = {
            "query": {
                "type": "string",
                "description": "Protein name to search for",
            }
        }
        self.required_params = list(self.parameters.keys())

    @cl.step(name="search_uniprot_by_name", type="tool")
    async def execute(self, query: str) -> str:
        """Execute UniProt name search"""
        with handle_tool_errors(self.name):
            logger.info(f"Searching UniProt for: {query}")
            results = await self._search(query)
            output = UniProtSearchResults.from_name_search(results)
            return output.model_dump_json()

    async def _search(self, query: str) -> dict:
        """Make async API call to UniProt"""
        params = {"query": query, "format": "json"}
        async with httpx.AsyncClient() as client:
            response = await client.get(self.invoke_url, params=params, timeout=30.0)
            response.raise_for_status()
            return response.json()


class UniProtIDSearchTool(BaseTool):
    invoke_url: ClassVar[str] = "https://rest.uniprot.org/uniprotkb/{uniprot_id}"

    def __init__(self):
        self.name = "search_uniprot_by_id"
        self.description = "This tool searches the UniProt database by UniProt ID."
        self.parameters = {
            "uniprot_id": {
                "type": "string",
                "description": "The UniProt ID to search for",
            },
        }
        self.required_params = list(self.parameters.keys())

    @cl.step(name="search_uniprot_by_id", type="tool")
    async def execute(self, uniprot_id: str) -> str:
        """Execute UniProt ID search"""
        with handle_tool_errors(self.name):
            logger.info(f"Searching UniProt for UniProt ID: {uniprot_id}")
            results = await self._search(uniprot_id)
            simplified = UniProtSimplified.from_full_entry(results)
            output = UniProtSearchResults.from_single_entry(simplified)
            return output.model_dump_json()

    async def _search(self, uniprot_id: str) -> dict:
        """Make async API call to UniProt"""
        url = self.invoke_url.format(uniprot_id=uniprot_id)
        async with httpx.AsyncClient() as client:
            response = await client.get(url, params={"format": "json"}, timeout=30.0)
            response.raise_for_status()
            return response.json()
        
class UniProtIDMappingTool(BaseTool):
    submit_url: ClassVar[str] = "https://rest.uniprot.org/idmapping/run"
    results_url: ClassVar[str] = "https://rest.uniprot.org/idmapping/results/{job_id}"

    def __init__(self):
        self.name = "map_ids_to_uniprot"
        self.description = (
            "Map gene names, KEGG IDs, or other identifiers to UniProt accessions."
        )
        self.parameters = {
            "ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "List of identifiers to map",
            },
            "from_db": {
                "type": "string",
                "description": "Source database (default: 'Gene_Name')",
            },
            "to_db": {
                "type": "string",
                "description": "Target database (default: 'UniProtKB')",
            },
            "taxId": {
                "type": "string",
                "description": "Optional taxonomy ID to filter results (e.g., '9606' for human)",
            },
        }
        self.required_params = ["ids"]

    async def execute(
        self,
        ids: List[str],
        from_db: str = "Gene_Name",
        to_db: str = "UniProtKB",
        taxId: Optional[str] = None
    ) -> str:
        with handle_tool_errors(self.name):
            logger.info(f"Mapping {len(ids)} IDs from {from_db} to {to_db}")
            raw_results = await self._map(ids, from_db, to_db, taxId)
            results = UniProtIDMappingResults.from_raw_list(raw_results.get("results", []))
            return results.model_dump_json()

    async def _fetch_results(self, job_id: str) -> dict:
        """Fetch mapping results from completed job"""

        async with httpx.AsyncClient() as client:
            response = await client.get(
                self.results_url.format(job_id=job_id),
                timeout=30.0
            )
            response.raise_for_status()
            raw_results = response.json()
            logger.info(f"Fetched results for job {job_id}")
            return raw_results
    
    async def _submit_job(self, ids: List[str], from_db: str = "Gene_Name", to_db: str = "UniProtKB", taxId: Optional[str] = None) -> str:
        """Submit ID mapping job and return job ID"""
        data = {"ids": ",".join(ids), "from": from_db, "to": to_db}

        if taxId:
            data["taxId"] = taxId
        
        async with httpx.AsyncClient() as client:
            response = await client.post(
                self.submit_url,
                data=data,
                timeout=30.0)
            response.raise_for_status()
            job_id = response.json()["jobId"]
            logger.info(f"Submitted job: {job_id}")
            return job_id
        
    async def _wait_for_job(self, job_id: str, wait_seconds: int = 10) -> None:
        """Wait for job to complete"""
        logger.debug(f"Waiting {wait_seconds}s for job {job_id} to complete")
        await asyncio.sleep(wait_seconds)
    
    async def _map(self, ids: List[str], from_db: str, to_db: str, taxId: Optional[str] = None) -> dict:
        job_id = await self._submit_job(ids, from_db, to_db, taxId)
        await self._wait_for_job(job_id)
        raw_results = await self._fetch_results(job_id)
        return raw_results
