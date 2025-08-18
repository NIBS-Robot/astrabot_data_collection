import unittest
import argparse
import random
from pathlib import Path
import logging
import json
import torch
from PIL import Image
from policy_learning.training.sampler.dataset_sampler import SkillTransitionSampler
from policy_learning.dataset.lerobot_dataset_training import LeRobotSingleDataset


class ConditionItemExtractor:
    def __init__(self, dataset: LeRobotSingleDataset, item_key: str, data_save_path: Path):
        self.dataset = dataset
        self.item_key = item_key
        self.data_save_path = data_save_path
        self.conversation_dict = {}

    def generate_conversation_template(self, condition_terms: str, images: list, answer: bool, conversation_id: str) -> dict:
        """Generate a conversation template for condition checking with images.
        
        Args:
            condition_terms: The condition to check (e.g., "object is grasped", "cup is on table")
            images: List of image paths/identifiers
            answer: True or False answer for the condition
            conversation_id: Unique identifier for this conversation
            
        Returns:
            Dictionary containing the conversation template
        """
        
        # Assert and create the correct number of image placeholders
        num_images = len(images)
        image_placeholders = ", ".join(["<image>"] * num_images)
        
        # Create structured prompt similar to MolmoAct inference but only asking for True/False
        human_question = f"""Here are the observations of cameras on a robot at the same time. True and False only, if this condition: {condition_terms} satisfy from this list of images {image_placeholders}

IMPORTANT: Answer with ONLY "True" or "False".

Rules:
- If ALL parts of the condition are satisfied, answer "True"
- If ANY part of the condition is NOT satisfied, answer "False"
- For AND conditions: ALL parts must be true
- For OR conditions: AT LEAST ONE part must be true
- For NOT conditions: the opposite must be true

Examples:
- If condition is "(glasses is not visible)" and glasses ARE visible → Answer: False
- If condition is "(box is on table) AND (box is red)" and box is on table but blue → Answer: False
- If condition is "(item A is present) OR (item B is present)" and only item A is present → Answer: True"""
        
        # Create the GPT response with True/False
        gpt_response = "True" if answer else "False"
        
        conversation_template = {
            "id": conversation_id,
            "images": images,  # Store the four image paths
            "conversations": [
                {
                    "from": "human", 
                    "value": human_question
                },
                {
                    "from": "gpt",
                    "value": gpt_response
                }
            ]
        }
        
        return conversation_template

    def save_video_frames(self, frame_index):
        # save video frame from frame_index to self.data_save_path / keys/ ids
        try:
            # Use the dataset's __getitem__ method to get the item properly
            item = self.dataset[frame_index]
            img_list = []
            
            # Get video keys from the dataset
            for video_key in self.dataset.meta.video_keys:
                if video_key in item:
                    # Create directory for this video key
                    video_dir = self.data_save_path / video_key
                    video_dir.mkdir(parents=True, exist_ok=True)
                    
                    # Get the video frame tensor
                    frame_tensor = item[video_key]
                    
                    # Handle different tensor shapes
                    if frame_tensor.dim() == 4:  # (T, C, H, W)
                        frame_tensor = frame_tensor[0]  # Take first frame (C, H, W)
                    
                    # Convert tensor to numpy array for saving
                    if frame_tensor.dtype == torch.float32:
                        # Convert from [0, 1] to [0, 255] if normalized
                        frame_tensor = (frame_tensor * 255).byte()
                    
                    # Convert from (C, H, W) to (H, W, C) for PIL
                    frame_np = frame_tensor.permute(1, 2, 0).numpy()
                    
                    # Save as PNG
                    frame_image = Image.fromarray(frame_np)
                    img_path = video_dir / f"{frame_index}.png"
                    frame_image.save(img_path)
                    img_list.append(str(img_path))
            
            return img_list
        except Exception as e:
            # Re-raise with the original frame_index for debugging
            raise Exception(f"Error processing frame {frame_index}: {str(e)}")

    def get_terminal_conditon(self, index: int) -> str:
        item = self.dataset.get_condition_check_item(index)
        return item["terminal_condition"]
    def get_initial_conditon(self, index: int) -> str:
        item = self.dataset.get_condition_check_item(index)
        return item["initial_condition"]
    
    def extract_condition_data(self, num_samples: int = 10) -> list:
        """Extract condition checking data from the dataset.
        
        Args:
            num_samples: Number of conversation samples to generate
            
        Returns:
            List of conversation templates
        """
        conversations = []
        sampler = SkillTransitionSampler(self.dataset)
        
        # Get transition indices
        transition_indices = list(sampler)
        
        for i in range(min(num_samples, len(transition_indices) // 4)):
            # Generate unique ID for this conversation
            
            
            # Sample 4 consecutive frames
            base_idx = i * 4
            if base_idx + 3 < len(transition_indices):
                selected_indices = transition_indices[base_idx:base_idx + 4]
                
                # Save video frames and get image paths
                try:
                    for idx in selected_indices:
                        images = self.save_video_frames(idx)
                        
                        # Determine frame position in skill
                        is_first_frame = (idx == 0 or self.dataset[idx-1]["task"] != self.dataset[idx]["task"])
                        is_last_frame = (idx == len(self.dataset)-1 or self.dataset[idx+1]["task"] != self.dataset[idx]["task"])
                        is_middle_frame = (not is_first_frame and not is_last_frame and 
                                         self.dataset[idx-1]["task"] == self.dataset[idx]["task"] and 
                                         self.dataset[idx+1]["task"] == self.dataset[idx]["task"])
                        
                        if is_first_frame:
                            # First frame: test both initial condition (True) and terminal condition (False)
                            # Initial condition conversation (ground truth: True)
                            conversation_id = f"{idx}_initial"
                            condition = self.get_initial_conditon(idx)
                            conversation = self.generate_conversation_template(condition, images, True, conversation_id)
                            conversations.append(conversation)
                            logging.info(f"Created first frame conversation with initial condition: '{condition}' -> True")
                            
                            # Terminal condition conversation (ground truth: False)
                            conversation_id = f"{idx}_terminal"
                            condition = self.get_terminal_conditon(idx)
                            conversation = self.generate_conversation_template(condition, images, False, conversation_id)
                            conversations.append(conversation)
                            logging.info(f"Created first frame conversation with terminal condition: '{condition}' -> False")
                            
                        elif is_middle_frame:
                            # Middle frame: test terminal condition (ground truth: False)
                            conversation_id = f"{idx}_middle"
                            condition = self.get_terminal_conditon(idx)
                            conversation = self.generate_conversation_template(condition, images, False, conversation_id)
                            conversations.append(conversation)
                            logging.info(f"Created middle frame conversation with terminal condition: '{condition}' -> False")
                            
                        elif is_last_frame:
                            # Final frame: test terminal condition (ground truth: True)
                            conversation_id = f"{idx}_final"
                            condition = self.get_terminal_conditon(idx)
                            conversation = self.generate_conversation_template(condition, images, True, conversation_id)
                            conversations.append(conversation)
                            logging.info(f"Created final frame conversation with terminal condition: '{condition}' -> True")
                        
                except Exception as e:
                    logging.warning(f"Failed to process frame indices {selected_indices}: {e}")
                    continue
        
        return conversations
    
    def save_conversations(self, conversations: list):
        """Save the generated conversations to a JSONL file."""
        # Create the directory if it doesn't exist
        self.data_save_path.mkdir(parents=True, exist_ok=True)
        
        # Save JSONL file directly in the directory
        jsonl_file = self.data_save_path / "conversations.jsonl"
        with open(jsonl_file, 'w') as f:
            for conversation in conversations:
                json.dump(conversation, f)
                f.write('\n')
        
        logging.info(f"Saved {len(conversations)} conversations to {jsonl_file} in JSONL format")
    
    def create_dataset(self, num_samples: int = 100):
        """Main method to create the condition checking dataset."""
        logging.info(f"Creating condition checking dataset with {num_samples} samples")
        
        conversations = self.extract_condition_data(num_samples)
        self.save_conversations(conversations)
        
        return conversations


def main():
    parser = argparse.ArgumentParser(description="Create condition checking conversation dataset")
    parser.add_argument("--dataset_path", type=str, required=True, 
                       help="Path to the LeRobot dataset")
    parser.add_argument("--output_path", type=str, required=True,
                       help="Path to save the generated conversation dataset (JSONL format)")
    parser.add_argument("--num_samples", type=int, default=100,
                       help="Number of conversation samples to generate")
    parser.add_argument("--item_key", type=str, default="observation.images.top",
                       help="Key for extracting images from dataset items")
    
    args = parser.parse_args()
    
    # Setup logging
    logging.basicConfig(level=logging.INFO)
    
    # Load dataset
    dataset = LeRobotSingleDataset(root=args.dataset_path)
    
    # Create extractor
    extractor = ConditionItemExtractor(
        dataset=dataset,
        item_key=args.item_key,
        data_save_path=Path(args.output_path)
    )
    
    # Generate conversations
    conversations = extractor.create_dataset(args.num_samples)
    
    print(f"Successfully created {len(conversations)} condition checking conversations")
    print(f"Sample conversation:")
    if conversations:
        print(json.dumps(conversations[0], indent=2))


if __name__ == "__main__":
    main()

