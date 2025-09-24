from robot_data_collection.common.dataset_recorders import LeRobotDatasetRecorder

class LeRobotEvalDatasetRecorder(LeRobotDatasetRecorder):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.model_name = kwargs.get("model_name", "N/A")

    def set_model_name(self, model_name: str):
        self.model_name = model_name
        self.data_collection_instruction = f"Model name updated to {model_name}"

    def save_episode(self, quality: str):
        super().save_episode(quality)
        self.additional_metadata["model_name"] = self.model_name
        self.dataset.save_episode(
            self.task_id,
            encode_videos=False,
            additional_metadata=self.additional_metadata,
        )