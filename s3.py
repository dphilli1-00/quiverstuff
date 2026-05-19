from chainlit.data.storage_clients.s3 import S3StorageClient
from chainlit.logger import logger


class CustomS3StorageClient(S3StorageClient):
    async def read_content(self, object_key: str, decode: bool = True) -> str:
        try:
            output = (
                self.client.get_object(Bucket=self.bucket, Key=object_key)
                .get("Body")
                .read()
            )
            if decode:
                output = output.decode("utf-8")
            return output
        except Exception as e:
            logger.warning(f"S3StorageClient, read_content error: {e}")
            return ""
