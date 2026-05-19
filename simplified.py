from typing import List, Dict, Optional

from pydantic import BaseModel, Field, computed_field

class UniProtSimplified(BaseModel):
    uniprot_id: str = Field(alias="primaryAccession")
    organism: str = Field(default="Unknown")
    protein_name: str
    sequence: str

    @computed_field
    def sequence_length(self) -> int:
        return len(self.sequence)

    @computed_field
    def truncated_sequence(self) -> str:
        """Returns sequence truncated with ... in the middle"""
        if len(self.sequence) <= 20:
            return self.sequence
        return f"{self.sequence[:10]}...{self.sequence[-10:]}"

    @computed_field
    def uniprot_entry_link(self) -> str:
        return f"https://uniprot.org/uniprotkb/{self.uniprot_id}"

    @classmethod
    def from_full_entry(cls, entry: dict) -> "UniProtSimplified":
        """Create simplified model from unvalidated entry dictionary"""
        protein_name = None
        protein_description = entry.get("proteinDescription", {})

        # Get recommended name if exists
        recommended_name = protein_description.get("recommendedName", {})
        if recommended_name and "fullName" in recommended_name:
            protein_name = recommended_name["fullName"]["value"]
        # Otherwise try submitted name
        elif "submittedName" in protein_description:
            submitted_names = protein_description["submittedName"]
            if submitted_names and "fullName" in submitted_names[0]:
                protein_name = submitted_names[0]["fullName"]["value"]
        # Fallback to UniProt ID or unknown
        else:
            protein_name = entry.get("uniProtkbId") or "Unknown protein name"

        return cls(
            primaryAccession=entry["primaryAccession"],
            protein_name=protein_name,
            sequence=entry["sequence"]["value"],
            organism=entry["organism"]["scientificName"],
        )


class UniProtSearchResults(BaseModel):
    """Model to handle both single and multiple entry results"""

    results: List[UniProtSimplified]

    @classmethod
    def from_name_search(cls, data: dict) -> "UniProtSearchResults":
        """Create from name search response"""
        entries = []
        for item in data["results"]:
            # Create simplified version directly from dict
            entries.append(UniProtSimplified.from_full_entry(item))
        return cls(results=entries)

    @classmethod
    def from_single_entry(cls, entry: UniProtSimplified) -> "UniProtSearchResults":
        """Create from a single entry response"""
        return cls(results=[entry])

class UniProtIDMappingResults(BaseModel):
    mappings: Dict[str, List[str]]  # Each source ID maps to a list of UniProt IDs
    
    @classmethod
    def from_raw_list(cls, raw_list: List[dict], k: Optional[int] = 3) -> "UniProtIDMappingResults":
        """Parse raw API results into structured mappings, optionally taking only the first k entries per source ID"""
        results: Dict[str, List[str]] = {}
        
        for item in raw_list:
            source_id = item["from"]
            uniprot_id = item["to"]
            
            if source_id not in results:
                results[source_id] = []
            
            if k is None or len(results[source_id]) < k:
                results[source_id].append(uniprot_id)
        
        return cls(mappings=results)
