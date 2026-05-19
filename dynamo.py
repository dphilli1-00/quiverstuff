from typing import Any, Dict, List, Optional

from chainlit.data.dynamodb import DynamoDBDataLayer
from chainlit.element import ElementDict
from chainlit.types import ThreadDict

from src.utils.logger import logger


class CustomDynamoDBDataLayer(DynamoDBDataLayer):
    async def get_element(
        self, thread_id: str, element_id: str
    ) -> Optional["ElementDict"]:
        logger.info("DynamoDB: get_element thread=%s element=%s", thread_id, element_id)

        response = self.client.get_item(
            TableName=self.table_name,
            Key={
                "PK": {"S": f"THREAD#{thread_id}"},
                "SK": {"S": f"ELEMENT#{element_id}"},
            },
        )

        if "Item" not in response:
            return None

        output = self._deserialize_item(response["Item"])
        logger.info("DynamoDB: get_element response=%s", output)
        url = await self.storage_provider.get_read_url(output["objectKey"])
        url = url.replace("http://localstack:4566", "http://localhost:4566")
        output["url"] = url
        return output

    async def get_thread(self, thread_id: str) -> "Optional[ThreadDict]":
        # Get all thread records
        thread_items: List[Any] = []

        cursor: Dict[str, Any] = {}
        while True:
            response = self.client.query(
                TableName=self.table_name,
                KeyConditionExpression="#pk = :pk",
                ExpressionAttributeNames={"#pk": "PK"},
                ExpressionAttributeValues={":pk": {"S": f"THREAD#{thread_id}"}},
                **cursor,
            )

            deserialized_items = map(self._deserialize_item, response["Items"])
            thread_items.extend(deserialized_items)

            if "LastEvaluatedKey" not in response:
                break
            cursor["ExclusiveStartKey"] = response["LastEvaluatedKey"]

        if len(thread_items) == 0:
            return None

        # process accordingly
        thread_dict: Optional[ThreadDict] = None
        steps = []
        elements = []

        for item in thread_items:
            if item["SK"] == "THREAD":
                thread_dict = item

            elif item["SK"].startswith("ELEMENT"):
                if "url" in item:
                    url = await self.storage_provider.get_read_url(item["objectKey"])
                    url = url.replace("http://localstack:4566", "http://localhost:4566")
                    item["url"] = url
                elements.append(item)

            elif item["SK"].startswith("STEP"):
                if "feedback" in item:  # Decimal is not json serializable
                    item["feedback"]["value"] = int(item["feedback"]["value"])
                steps.append(item)

        if not thread_dict:
            if len(thread_items) > 0:
                logger.warning(
                    "DynamoDB: found orphaned items for thread=%s", thread_id
                )
            return None

        steps.sort(key=lambda i: i["createdAt"])
        thread_dict.update(
            {
                "steps": steps,
                "elements": elements,
            }
        )

        return thread_dict

    async def store_file(
        self,
        filename: str,
        data: bytes | str,
        mime: str = "application/octet-stream",
        overwrite: bool = True,
    ) -> str:
        context_user = self.context.session.user
        user_folder = getattr(context_user, "id", "unknown")
        thread_id = getattr(self.context.session, "thread_id", "generated_files")
        file_object_key = f"{user_folder}/{thread_id}/{filename}"
        await self.storage_provider.upload_file(
            object_key=file_object_key,
            data=data,
            mime=mime,
            overwrite=overwrite,
        )
        return file_object_key

    async def read_file(self, object_key: str, decode: bool = True) -> str | bytes:
        return await self.storage_provider.read_content(object_key, decode)
