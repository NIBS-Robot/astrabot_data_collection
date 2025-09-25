from pathlib import Path
from typing import List, Dict, Any, Union, BinaryIO, Optional
from datetime import datetime
import boto3
from botocore.exceptions import ClientError, NoCredentialsError
from botocore.response import StreamingBody
from loguru import logger
from .models import FileObject


class S3StorageException(Exception):
    """Custom exception for S3 storage operations"""

    pass


class S3Storage:
    """
    S3-based storage implementation for dataset and file operations.

    This class provides an interface for interacting with S3 that mirrors
    local filesystem operations, making it easy to migrate from local storage.
    """

    def __init__(
        self,
        bucket_name: str,
        access_key: Optional[str] = None,
        secret_key: Optional[str] = None,
        endpoint_url: Optional[str] = None,
    ):
        """
        Initialize S3 storage client.

        Args:
            bucket_name: S3 bucket name
            access_key: AWS access key ID (optional if using IAM roles/env vars)
            secret_key: AWS secret access key (optional if using IAM roles/env vars)
            endpoint_url: Custom S3 endpoint for S3-compatible services
            Note: All keys are repo-scoped. No path prefix is used.
        """
        self.bucket_name = bucket_name

        # Configure S3 client
        session_config = {}
        if access_key and secret_key:
            session_config.update(
                {
                    "aws_access_key_id": access_key,
                    "aws_secret_access_key": secret_key,
                }
            )

        client_config = {}
        if endpoint_url:
            client_config["endpoint_url"] = endpoint_url

        try:
            self.s3_client = boto3.client("s3", **session_config, **client_config)
            self.s3_resource = boto3.resource("s3", **session_config, **client_config)

            # Optional: verify the default bucket (may not be used for repo-scoped ops)
            try:
                self._verify_bucket_access(bucket_name)
            except Exception as e:
                logger.warning(f"Default bucket access check failed: {e}")

        except NoCredentialsError:
            raise S3StorageException(
                "AWS credentials not found. Please configure credentials."
            )
        except Exception as e:
            raise S3StorageException(f"Failed to initialize S3 client: {str(e)}")

    def _verify_bucket_access(self, bucket: Optional[str] = None):
        """Verify that a bucket exists and is accessible"""
        try:
            self.s3_client.head_bucket(Bucket=bucket or self.bucket_name)
        except ClientError as e:
            error_code = e.response["Error"]["Code"]
            if error_code == "404":
                raise S3StorageException(
                    f"Bucket '{bucket or self.bucket_name}' not found"
                )
            elif error_code == "403":
                raise S3StorageException(
                    f"Access denied to bucket '{bucket or self.bucket_name}'"
                )
            else:
                raise S3StorageException(f"Error accessing bucket: {str(e)}")

    def _get_s3_key(self, path: Union[str, Path]) -> str:
        """Convert a logical path to an S3 key (identity with repo-scoped paths)."""
        path_str = str(path).strip("/")
        return path_str

    def _parse_s3_key(self, key: str) -> str:
        """Return logical path from S3 key (identity)."""
        return key

    def _split_repo_path(self, path: Union[str, Path]) -> tuple[str, str]:
        """Split a logical path into (repo, relative_path)."""
        p = str(path).strip("/")
        if not p:
            return "", ""
        if "/" in p:
            repo, rel = p.split("/", 1)
        else:
            repo, rel = p, ""
        return repo, rel

    def object_exists(self, path: Union[str, Path]) -> bool:
        """Check if an object exists in S3"""
        try:
            repo, rel = self._split_repo_path(path)
            if not repo:
                return False
            key = rel
            self.s3_client.head_object(Bucket=repo, Key=key)
            return True
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                return False
            raise S3StorageException(f"Error checking object existence: {str(e)}")

    def is_dataset_path(self, path: Union[str, Path]) -> bool:
        """
        Check if a path is a valid dataset path in S3.

        A valid dataset path contains a meta/info.json file.
        """
        try:
            info_key = f"{str(path).strip('/')}/meta/info.json"
            return self.object_exists(info_key)
        except Exception as e:
            logger.error(f"Error checking dataset path {path}: {str(e)}")
            return False

    def list_datasets(self, path: Union[str, Path] = "") -> list[str]:
        """
        Find and list all datasets under a given S3 path.

        Returns a list of dataset paths (without the S3 prefix).

        Warning: this method is slow and should not be used in production.
        """

        def _list_datasets_under_prefix(prefix: str, bucket: str) -> list[str]:
            datasets = []
            paginator = self.s3_client.get_paginator("list_objects_v2")
            pages = paginator.paginate(Bucket=bucket, Prefix=prefix, Delimiter="/")
            for page in pages:
                if not page.get("CommonPrefixes"):
                    continue
                for obj in page["CommonPrefixes"]:
                    full_path = f"{bucket}/{obj['Prefix'].rstrip('/')}"
                    if self.is_dataset_path(full_path):
                        logger.debug(f"Found dataset: {full_path}")
                        datasets.append(full_path)
                    else:
                        # Recursively search subdirectories
                        datasets.extend(
                            _list_datasets_under_prefix(obj["Prefix"], bucket)
                        )
            return datasets

        # Parse the path to get repo and branch
        path_str = str(path).strip("/")
        if not path_str:
            # If no path provided, use default
            return _list_datasets_under_prefix("datasets", self.bucket_name)

        # Split repo/branch path
        parts = path_str.split("/", 1)
        if len(parts) >= 1:
            repo = parts[0]
            prefix = parts[1] if len(parts) > 1 else ""

            # Use the repo as bucket and search from the branch prefix
            return _list_datasets_under_prefix(prefix, repo)

        return []

    def get_object_metadata(self, path: Union[str, Path]) -> Dict[str, Any]:
        """Get metadata for an S3 object"""
        try:
            repo, rel = self._split_repo_path(path)
            if not repo:
                raise S3StorageException("Missing repository in path")
            key = rel
            response = self.s3_client.head_object(Bucket=repo, Key=key)

            return {
                "name": Path(path).name,
                "path": str(path),
                "size": response["ContentLength"],
                "created_at": response.get("LastModified", datetime.now()),
                "modified_at": response.get("LastModified", datetime.now()),
                "content_type": response.get("ContentType", "application/octet-stream"),
                "etag": response.get("ETag", "").strip('"'),
            }
        except ClientError as e:
            if e.response["Error"]["Code"] == "404":
                raise S3StorageException(f"Object not found: {path}")
            raise S3StorageException(f"Error getting object metadata: {str(e)}")

    def list_objects(
        self, path: Union[str, Path] = "", recursive: bool = False
    ) -> List[FileObject]:
        """
        List objects in S3 under a given path prefix.

        Args:
            path: The path prefix to search under
            recursive: If True, list all objects recursively; if False, only direct children

        Returns:
            List of object metadata dictionaries
        """
        try:
            repo, rel = self._split_repo_path(path)
            if not repo:
                # Listing root without repo is not supported via S3 (handled at router with LakeFS)
                return []
            prefix = rel.strip("/") if path else ""
            if prefix and not prefix.endswith("/"):
                prefix += "/"

            objects = []
            delimiter = None if recursive else "/"

            paginator = self.s3_client.get_paginator("list_objects_v2")
            page_iterator = paginator.paginate(
                Bucket=repo, Prefix=prefix, Delimiter=delimiter
            )

            for page in page_iterator:
                # Add files
                if "Contents" in page:
                    for obj in page["Contents"]:
                        # Skip the prefix itself if it appears as an object
                        if obj["Key"] == prefix.rstrip("/"):
                            continue

                        logical_path = self._parse_s3_key(
                            f"{repo}/" + obj["Key"]
                        )  # include repo in returned path
                        objects.append(
                            FileObject(
                                name=Path(logical_path).name,
                                path=logical_path,
                                size=obj["Size"],
                                created_at=obj["LastModified"],
                                modified_at=obj["LastModified"],
                                is_file=True,
                                is_directory=False,
                            )
                        )

                # Add directories (common prefixes)
                if "CommonPrefixes" in page:
                    for prefix_info in page["CommonPrefixes"]:
                        dir_key = prefix_info["Prefix"].rstrip("/")
                        logical_path = self._parse_s3_key(f"{repo}/" + dir_key)
                        objects.append(
                            FileObject(
                                name=Path(logical_path).name,
                                path=logical_path,
                                size=0,
                                created_at=datetime.now(),
                                modified_at=datetime.now(),
                                is_file=False,
                                is_directory=True,
                                is_dataset=self.is_dataset_path(logical_path),
                            )
                        )

            return objects

        except Exception as e:
            logger.error(f"Error listing objects in path {path}: {str(e)}")
            raise S3StorageException(f"Failed to list objects: {str(e)}")

    def get_file_stream(self, path: Union[str, Path]) -> StreamingBody:
        """Get a streaming file object from S3"""
        try:
            repo, rel = self._split_repo_path(path)
            if not repo:
                raise S3StorageException("Missing repository in path")
            key = rel
            response = self.s3_client.get_object(Bucket=repo, Key=key)
            return response["Body"]
        except ClientError as e:
            if e.response["Error"]["Code"] == "NoSuchKey":
                raise S3StorageException(f"File not found: {path}")
            raise S3StorageException(f"Error getting file stream: {str(e)}")

    def get_file_stream_presigned(
        self, path: Union[str, Path], expiration: int = 3600
    ) -> str:
        """
        Generate a pre-signed URL for direct S3 file access.

        Args:
            path: Path to the file in the bucket
            expiration: Time in seconds for the URL to remain valid (default 1 hour)

        Returns:
            Pre-signed URL string that can be used to directly access the file

        Raises:
            S3StorageException: If the pre-signed URL cannot be generated
        """
        try:
            repo, rel = self._split_repo_path(path)
            if not repo:
                raise S3StorageException("Missing repository in path")
            key = rel

            # Check if object exists first
            try:
                self.s3_client.head_object(Bucket=repo, Key=key)
            except ClientError as e:
                if e.response["Error"]["Code"] == "404":
                    raise S3StorageException(f"File not found: {path}")

            # Generate pre-signed URL
            presigned_url = self.s3_client.generate_presigned_url(
                "get_object",
                Params={"Bucket": repo, "Key": key},
                ExpiresIn=expiration,
            )

            return presigned_url

        except ClientError as e:
            raise S3StorageException(f"Error generating pre-signed URL: {str(e)}")
        except Exception as e:
            raise S3StorageException(
                f"Unexpected error generating pre-signed URL: {str(e)}"
            )

    def read_file_content(
        self, path: Union[str, Path], encoding: str = "utf-8"
    ) -> Union[str, bytes]:
        """Read the complete content of a file from S3"""
        try:
            stream = self.get_file_stream(path)
            content = stream.read()

            if encoding:
                try:
                    return content.decode(encoding)
                except UnicodeDecodeError:
                    logger.warning(
                        f"Failed to decode {path} with {encoding}, returning bytes"
                    )
                    return content
            return content

        except Exception as e:
            raise S3StorageException(f"Error reading file content: {str(e)}")

    def upload_file(
        self,
        local_path: Union[str, Path],
        s3_path: Union[str, Path],
        content_type: Optional[str] = None,
    ) -> bool:
        """Upload a local file to S3"""
        try:
            repo, rel = self._split_repo_path(s3_path)
            if not repo:
                raise S3StorageException("Missing repository in path")
            key = rel
            extra_args = {}

            if content_type:
                extra_args["ContentType"] = content_type

            self.s3_client.upload_file(str(local_path), repo, key, ExtraArgs=extra_args)
            return True

        except Exception as e:
            logger.error(f"Error uploading file {local_path} to {s3_path}: {str(e)}")
            raise S3StorageException(f"Failed to upload file: {str(e)}")

    def upload_fileobj(
        self,
        file_obj: BinaryIO,
        s3_path: Union[str, Path],
        content_type: Optional[str] = None,
    ) -> bool:
        """Upload a file-like object to S3"""
        try:
            repo, rel = self._split_repo_path(s3_path)
            if not repo:
                raise S3StorageException("Missing repository in path")
            key = rel
            extra_args = {}

            if content_type:
                extra_args["ContentType"] = content_type

            self.s3_client.upload_fileobj(file_obj, repo, key, ExtraArgs=extra_args)
            return True

        except Exception as e:
            logger.error(f"Error uploading file object to {s3_path}: {str(e)}")
            raise S3StorageException(f"Failed to upload file object: {str(e)}")

    def delete_object(self, path: Union[str, Path]) -> bool:
        """Delete an object from S3"""
        try:
            repo, rel = self._split_repo_path(path)
            if not repo:
                raise S3StorageException("Missing repository in path")
            key = rel
            self.s3_client.delete_object(Bucket=repo, Key=key)
            return True

        except Exception as e:
            logger.error(f"Error deleting object {path}: {str(e)}")
            raise S3StorageException(f"Failed to delete object: {str(e)}")

    def calculate_directory_size(self, path: Union[str, Path]) -> Dict[str, Any]:
        """Calculate the total size and file count for a directory in S3"""
        try:
            objects = self.list_objects(path, recursive=True)
            files = [obj for obj in objects if obj.is_file]

            total_size = sum(obj.size for obj in files)
            file_count = len(files)

            return {
                "total_size_bytes": total_size,
                "file_count": file_count,
                "directory_count": len([obj for obj in objects if obj.is_directory]),
            }

        except Exception as e:
            logger.error(f"Error calculating directory size for {path}: {str(e)}")
            return {"total_size_bytes": 0, "file_count": 0, "directory_count": 0}
