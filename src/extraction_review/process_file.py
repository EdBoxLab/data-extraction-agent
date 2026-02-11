import asyncio
import json
import logging
from typing import Annotated, Any, Literal

from llama_cloud import AsyncLlamaCloud
from llama_cloud.types.beta.extracted_data import ExtractedData, InvalidExtractionData
from pydantic import BaseModel
from workflows import Context, Workflow, step
from workflows.events import Event, StartEvent, StopEvent
from workflows.resource import Resource, ResourceConfig

from .clients import agent_name, get_llama_cloud_client, project_id
from .config import EXTRACTED_DATA_COLLECTION, ExtractConfig, get_extraction_schema

logger = logging.getLogger(__name__)


class FileEvent(StartEvent):
    file_id: str
    file_hash: str | None = None


class Status(Event):
    level: Literal["info", "warning", "error"]
    message: str


class ExtractedEvent(Event):
    data: ExtractedData


class ExtractedInvalidEvent(Event):
    """Event for extraction results that failed validation."""

    data: ExtractedData[dict[str, Any]]


class ExtractionState(BaseModel):
    file_id: str | None = None


class ProcessFileWorkflow(Workflow):
    """Extract Knowledge Graph from educational documents for RAG and 3D visualization."""

    @step()
    async def extract_and_save(
        self,
        event: FileEvent,
        ctx: Context[ExtractionState],
        llama_cloud_client: Annotated[
            AsyncLlamaCloud, Resource(get_llama_cloud_client)
        ],
        extract_config: Annotated[
            ExtractConfig,
            ResourceConfig(
                config_file="configs/config.json",
                path_selector="extract",
                label="Extraction Settings",
                description="Knowledge Graph extraction settings for educational content",
            ),
        ],
    ) -> StopEvent:
        """Extract Knowledge Graph and save for review in a single optimized step."""
        file_id = event.file_id
        logger.info(f"Processing file {file_id}")
        ctx.write_event_to_stream(
            Status(level="info", message=f"Starting extraction for file {file_id}")
        )

        # Start extraction job
        extract_job = await llama_cloud_client.extraction.run(
            config=extract_config.settings.model_dump(),
            data_schema=extract_config.json_schema,
            file_id=file_id,
            project_id=project_id,
        )

        # Wait for extraction to complete
        await llama_cloud_client.extraction.jobs.wait_for_completion(extract_job.id)

        # Get result and run details in parallel
        extracted_result, = await asyncio.gather(
            llama_cloud_client.extraction.jobs.get_result(extract_job.id),
        )
        extract_run = await llama_cloud_client.extraction.runs.get(
            run_id=extracted_result.run_id
        )

        # Get file info from extraction result
        filename = extract_run.file.name if extract_run.file else f"file-{file_id}"
        file_hash = event.file_hash or (extract_run.file.external_file_id if extract_run.file else None)

        # Validate and parse extraction result
        extracted_event: ExtractedEvent | ExtractedInvalidEvent
        logger.info(f"Extracted data: {json.dumps(extracted_result.model_dump(), indent=2)}")
        schema_class = get_extraction_schema(extract_config.json_schema)

        try:
            data = ExtractedData.from_extraction_result(
                result=extract_run,
                schema=schema_class,
                file_name=filename,
                file_id=file_id,
                file_hash=file_hash,
            )
            extracted_event = ExtractedEvent(data=data)
        except InvalidExtractionData as e:
            logger.error(f"Error validating extracted data: {e}", exc_info=True)
            extracted_event = ExtractedInvalidEvent(data=e.invalid_item)

        # Stream result to client
        ctx.write_event_to_stream(extracted_event)

        # Prepare data for storage
        extracted_data = extracted_event.data
        data_dict = extracted_data.model_dump()
        deployment = agent_name or "_public"

        # Delete old records and save new data
        if extracted_data.file_hash is not None:
            delete_result = await llama_cloud_client.beta.agent_data.delete_by_query(
                deployment_name=deployment,
                collection=EXTRACTED_DATA_COLLECTION,
                filter={"file_hash": {"eq": extracted_data.file_hash}},
            )
            if delete_result.deleted_count > 0:
                logger.info(
                    f"Removed {delete_result.deleted_count} existing record(s) "
                    f"for file {filename}"
                )

        # Save new data
        item = await llama_cloud_client.beta.agent_data.agent_data(
            data=data_dict,
            deployment_name=deployment,
            collection=EXTRACTED_DATA_COLLECTION,
        )

        logger.info(f"Recorded extracted data for file {filename}")
        ctx.write_event_to_stream(
            Status(level="info", message=f"Completed extraction for {filename}")
        )

        return StopEvent(result=item.id)


workflow = ProcessFileWorkflow(timeout=None)

if __name__ == "__main__":
    from pathlib import Path

    from dotenv import load_dotenv

    load_dotenv()
    logging.basicConfig(level=logging.INFO)

    async def main():
        file = await get_llama_cloud_client().files.create(
            file=Path("test.pdf").open("rb"),
            purpose="extract",
        )
        await workflow.run(start_event=FileEvent(file_id=file.id))

    asyncio.run(main())
