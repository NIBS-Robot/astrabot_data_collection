from abc import ABC, abstractmethod

class DoraNode(ABC):
    """
    Basic interface for dora node class.
    """             
    @abstractmethod
    def run(self):
        """
        run the dora node.
        """
        pass

    @classmethod
    @abstractmethod
    def get_yaml(cls):
        """
        generate dora node yaml config for comfyui
        :return: dict
        """
        pass