from typing import List, Optional, TypedDict

class ConversationState(TypedDict):
    """Состояние агента между узлами графа."""
    query: str                           
    context: Optional[str]               
    web_results: Optional[str]           
    answer: Optional[str]                
    history: List[dict]                  
