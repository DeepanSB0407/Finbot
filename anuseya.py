from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed
import torch
import logging
from typing import List, Dict, Optional
from dataclasses import dataclass
from enum import Enum

class UserType(Enum):
    STUDENT = "student"
    PROFESSIONAL = "professional"

@dataclass
class UserProfile:
    user_type: UserType
    experience_level: str = "beginner"  # beginner, intermediate, advanced
    age_range: Optional[str] = None
    income_range: Optional[str] = None

class PersonalFinanceChatbot:
    def __init__(self, model_path: str = "ibm-granite/granite-3.3-2b-instruct", 
                 device: str = "cuda", seed: int = 42):
        """
        Initialize the Personal Finance Chatbot
        
        Args:
            model_path: Path to the AI model
            device: Computing device (cuda/cpu)
            seed: Random seed for reproducible responses
        """
        self.model_path = model_path
        self.device = self._setup_device(device)
        self.seed = seed
        self.conversation_history: List[Dict] = []
        self.user_profile: Optional[UserProfile] = None
        
        # Initialize model and tokenizer with error handling
        self._load_model()
        self._setup_logging()
    
    def _setup_device(self, preferred_device: str) -> str:
        """Setup and validate computing device"""
        if preferred_device == "cuda" and not torch.cuda.is_available():
            logging.warning("CUDA requested but not available. Falling back to CPU.")
            return "cpu"
        return preferred_device
    
    def _load_model(self):
        """Load model and tokenizer with error handling"""
        try:
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_path,
                device_map=self.device,
                torch_dtype=torch.bfloat16,
            )
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
            logging.info(f"Model loaded successfully on {self.device}")
        except Exception as e:
            logging.error(f"Failed to load model: {e}")
            raise
    
    def _setup_logging(self):
        """Setup logging for the chatbot"""
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s'
        )
    
    def set_user_profile(self, user_type: UserType, experience_level: str = "beginner",
                        age_range: str = None, income_range: str = None):
        """Set user profile for personalized responses"""
        self.user_profile = UserProfile(
            user_type=user_type,
            experience_level=experience_level,
            age_range=age_range,
            income_range=income_range
        )
        logging.info(f"User profile set: {user_type.value}, {experience_level}")
    
    def _get_system_prompt(self) -> str:
        """Generate system prompt based on user profile"""
        if not self.user_profile:
            return "You are a helpful personal finance assistant."
        
        base_prompt = "You are a knowledgeable personal finance assistant specializing in "
        
        if self.user_profile.user_type == UserType.STUDENT:
            return (f"{base_prompt}student finances. Focus on budgeting for limited income, "
                   f"student loans, building credit, and entry-level investing. Use simple, "
                   f"encouraging language and practical examples relevant to student life.")
        else:  # PROFESSIONAL
            return (f"{base_prompt}professional financial planning. Provide comprehensive "
                   f"advice on career-level investing, tax optimization, retirement planning, "
                   f"and wealth building. Use professional terminology while remaining clear.")
    
    def _prepare_conversation(self, user_message: str) -> List[Dict]:
        """Prepare conversation with system prompt and history"""
        conversation = [{"role": "system", "content": self._get_system_prompt()}]
        
        # Add relevant conversation history (last 6 exchanges to manage context)
        recent_history = self.conversation_history[-6:] if len(self.conversation_history) > 6 else self.conversation_history
        conversation.extend(recent_history)
        
        # Add current user message
        conversation.append({"role": "user", "content": user_message})
        
        return conversation
    
    def generate_response(self, user_message: str, max_tokens: int = 2048) -> str:
        """
        Generate response to user message
        
        Args:
            user_message: User's financial question
            max_tokens: Maximum tokens in response
            
        Returns:
            Generated response string
        """
        try:
            # Prepare conversation with context
            conversation = self._prepare_conversation(user_message)
            
            # Tokenize
            input_ids = self.tokenizer.apply_chat_template(
                conversation, 
                return_tensors="pt", 
                return_dict=True, 
                add_generation_prompt=True
            ).to(self.device)
            
            # Generate with consistent seed
            set_seed(self.seed)
            with torch.no_grad():
                output = self.model.generate(
                    **input_ids,
                    max_new_tokens=max_tokens,
                    temperature=0.7,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id
                )
            
            # Decode response
            response = self.tokenizer.decode(
                output[0, input_ids["input_ids"].shape[1]:], 
                skip_special_tokens=True
            )
            
            # Update conversation history
            self.conversation_history.extend([
                {"role": "user", "content": user_message},
                {"role": "assistant", "content": response}
            ])
            
            return response
            
        except Exception as e:
            logging.error(f"Error generating response: {e}")
            return "I apologize, but I encountered an error processing your request. Please try again."
    
    def clear_conversation(self):
        """Clear conversation history"""
        self.conversation_history = []
        logging.info("Conversation history cleared")
    
    def get_financial_categories(self) -> List[str]:
        """Return supported financial categories"""
        return [
            "Budgeting & Saving",
            "Investing & Portfolio Management", 
            "Tax Planning & Optimization",
            "Debt Management",
            "Retirement Planning",
            "Insurance & Risk Management",
            "Credit Building & Management",
            "Emergency Fund Planning"
        ]

# Usage Example
def main():
    # Initialize chatbot
    chatbot = PersonalFinanceChatbot()
    
    # Set user profile (student vs professional)
    chatbot.set_user_profile(
        user_type=UserType.STUDENT, 
        experience_level="beginner"
    )
    
    # Sample financial questions
    questions = [
        "How should I start building an emergency fund as a college student?",
        "What's the difference between a Roth IRA and traditional IRA?",
        "How can I improve my credit score while in school?"
    ]
    
    print("=== Personal Finance Chatbot ===\n")
    
    for question in questions:
        print(f"User: {question}")
        response = chatbot.generate_response(question)
        print(f"Assistant: {response}\n")
        print("-" * 80 + "\n")

if __name__ == "__main__":
    main()