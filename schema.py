from pydantic import BaseModel, Field
from typing import List, Optional

class PromiseEvidence(BaseModel):
    """
    Represents a specific promise or target made by a company, along with its status
    or evidence if known.
    """
    year_made: int = Field(description="The year the promise was made (e.g., year of the annual report).")
    topic: str = Field(description="The high level topic (e.g., Environment, Finance, Strategy, Compliance).")
    promise_statement: str = Field(description="The quoted or paraphrased promise/target made by the company.")
    target_year: Optional[int] = Field(None, description="The target year for this promise to be achieved, if stated.")
    evidence_statement: Optional[str] = Field(None, description="Any subsequent evidence found regarding if this promise was kept.")
    status: Optional[str] = Field(None, description="The current status: 'Achieved', 'Missed', 'In Progress', or 'Unknown'.")
    source_context: str = Field(description="The raw text snippet that this was extracted from.")

class ExtractionResult(BaseModel):
    """
    Container for multiple extracted promises from a document chunk.
    """
    promises: List[PromiseEvidence] = Field(default_factory=list, description="A list of promises extracted from the text.")
