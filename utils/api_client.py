"""
API Client for fetching conversation data from 91w_aicallcenter API
"""
import os
import json
import aiohttp
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger(__name__)

class ConversationApiClient:
    """Client for fetching conversation data from the API"""
    
    def __init__(self):
        # Try multiple environment variable names for flexibility
        self.base_url = (
            os.getenv("AICALL_CENTER_API_URL") or 
            os.getenv("API_BASE_URL") or 
            "http://localhost:6011/api"
        )
        self.api_token = os.getenv("AICALL_CENTER_API_TOKEN", "")
        self.session: Optional[aiohttp.ClientSession] = None
        
        # Log the URL being used for debugging
        logger.info(f"🔗 ConversationApiClient initialized with base_url: {self.base_url}")
        if not self.api_token:
            logger.warning("⚠️ No AICALL_CENTER_API_TOKEN found - API calls may fail if authentication is required")
    
    async def _get_session(self) -> aiohttp.ClientSession:
        """Get or create aiohttp session"""
        if self.session is None or self.session.closed:
            headers = {}
            if self.api_token:
                headers["Authorization"] = f"Bearer {self.api_token}"
            self.session = aiohttp.ClientSession(headers=headers)
        return self.session
    
    async def close(self):
        """Close the session"""
        if self.session and not self.session.closed:
            await self.session.close()
    
    async def get_conversation_template(
        self, 
        conversation_id: int, 
        brand_id: Optional[str] = None
    ) -> Optional[Dict[str, Any]]:
        """Fetch conversation template by conversation_id"""
        try:
            session = await self._get_session()
            url = f"{self.base_url}/conversation-templates/by-conversation-id/{conversation_id}"
            if brand_id:
                url += f"?brandId={brand_id}"
            
            async with session.get(url) as response:
                text = await response.text()  # Read as text first
                if response.status == 200:
                    if not text or text.strip() == '' or text.strip() == 'null':
                        logger.warning("Empty or null response from conversation template endpoint")
                        return None
                    try:
                        data = json.loads(text)  # Parse JSON from text
                    except json.JSONDecodeError:
                        logger.warning(f"Invalid JSON response from conversation template: {text[:100]}")
                        return None
                    
                    if data is None:
                        logger.warning("Null response from conversation template endpoint")
                        return None
                    # Handle NestJS response format
                    if isinstance(data, dict) and "data" in data:
                        return data["data"]
                    return data
                elif response.status == 404:
                    logger.warning(f"Conversation template {conversation_id} not found")
                    return None
                else:
                    logger.error(f"Failed to fetch conversation template: {response.status} - {text}")
                    return None
        except Exception as e:
            logger.error(f"Error fetching conversation template: {e}")
            return None
    
    async def get_agent_instructions(
        self, 
        brand_id: Optional[str] = None,
        conversation_id: Optional[int] = None,
        use_default: bool = True
    ) -> Optional[Dict[str, Any]]:
        """Fetch agent instructions"""
        try:
            session = await self._get_session()
            if use_default:
                url = f"{self.base_url}/agent-instructions/default"
            else:
                url = f"{self.base_url}/agent-instructions/by-conversation-id/{conversation_id}" if conversation_id is not None else f"{self.base_url}/agent-instructions"
            
            params = []
            if brand_id:
                params.append(f"brandId={brand_id}")
            if conversation_id is not None and use_default:
                params.append(f"conversationId={conversation_id}")
            
            if params:
                url += f"?{'&'.join(params)}" if "?" not in url else f"&{'&'.join(params)}"
            
            async with session.get(url) as response:
                text = await response.text()  # Read as text first
                if response.status == 200:
                    if not text or text.strip() == '' or text.strip() == 'null':
                        logger.warning("Empty or null response from agent instructions endpoint")
                        return None
                    try:
                        data = json.loads(text)  # Parse JSON from text
                    except json.JSONDecodeError:
                        logger.warning(f"Invalid JSON response from agent instructions: {text[:100]}")
                        return None
                    
                    if data is None:
                        logger.warning("Null response from agent instructions endpoint")
                        return None
                    if isinstance(data, dict) and "data" in data:
                        return data["data"]
                    return data
                elif response.status == 404:
                    logger.warning(f"Agent instructions for conversation_id {conversation_id} not found")
                    return None
                else:
                    logger.error(f"Failed to fetch agent instructions: {response.status} - {text}")
                    return None
        except Exception as e:
            logger.error(f"Error fetching agent instructions: {e}")
            return None
    
    async def get_response_scripts(
        self, 
        brand_id: Optional[str] = None,
        conversation_id: Optional[int] = None,
        use_default: bool = True
    ) -> Optional[Dict[str, Any]]:
        """Fetch response scripts"""
        try:
            session = await self._get_session()
            if use_default:
                url = f"{self.base_url}/response-scripts/default"
            else:
                url = f"{self.base_url}/response-scripts/by-conversation-id/{conversation_id}" if conversation_id is not None else f"{self.base_url}/response-scripts"
            
            params = []
            if brand_id:
                params.append(f"brandId={brand_id}")
            if conversation_id is not None and use_default:
                params.append(f"conversationId={conversation_id}")
            
            if params:
                url += f"?{'&'.join(params)}" if "?" not in url else f"&{'&'.join(params)}"
            
            async with session.get(url) as response:
                text = await response.text()  # Read as text first
                logger.debug(f"Response scripts - Status: {response.status}, Content-Type: {response.headers.get('Content-Type', 'N/A')}, Body length: {len(text) if text else 0}")
                if response.status == 200:
                    if not text or text.strip() == '' or text.strip() == 'null':
                        logger.warning(f"Empty or null response from response scripts endpoint. Raw response: '{text[:200]}'")
                        return None
                    try:
                        data = json.loads(text)  # Parse JSON from text
                    except json.JSONDecodeError:
                        logger.warning(f"Invalid JSON response from response scripts: {text[:100]}")
                        return None
                    
                    if data is None:
                        logger.warning("Null response from response scripts endpoint")
                        return None
                    if isinstance(data, dict) and "data" in data:
                        return data["data"]
                    return data
                elif response.status == 404:
                    logger.warning(f"Response scripts for conversation_id {conversation_id} not found")
                    return None
                else:
                    logger.error(f"Failed to fetch response scripts: {response.status} - {text}")
                    return None
        except Exception as e:
            logger.error(f"Error fetching response scripts: {e}")
            return None
    
    async def get_conversation_scenarios(
        self, 
        brand_id: Optional[str] = None,
        conversation_id: Optional[int] = None,
        use_default: bool = True
    ) -> Optional[Dict[str, Any]]:
        """Fetch conversation scenarios"""
        try:
            session = await self._get_session()
            if use_default:
                url = f"{self.base_url}/conversation-scenarios/default"
            else:
                url = f"{self.base_url}/conversation-scenarios"
            
            params = []
            if brand_id:
                params.append(f"brandId={brand_id}")
            if conversation_id is not None:
                params.append(f"conversationId={conversation_id}")
            
            if params:
                url += f"?{'&'.join(params)}" if "?" not in url else f"&{'&'.join(params)}"
            
            async with session.get(url) as response:
                if response.status == 200:
                    # Read response as text first to handle empty/null responses
                    text = await response.text()
                    
                    # Handle empty or null responses
                    if not text or text.strip() == '' or text.strip() == 'null':
                        logger.warning("Empty or null response from conversation scenarios endpoint")
                        return None
                    
                    # Parse as JSON
                    try:
                        data = json.loads(text)
                    except json.JSONDecodeError as e:
                        logger.warning(f"Invalid JSON response from conversation scenarios: {text[:100]}, error: {e}")
                        return None
                    
                    # Handle null response
                    if data is None:
                        logger.warning("Null response from conversation scenarios endpoint")
                        return None
                    if isinstance(data, dict) and "data" in data:
                        return data["data"]
                    return data
                elif response.status == 404:
                    logger.warning("Default conversation scenarios not found")
                    return None
                else:
                    error_text = await response.text()
                    logger.error(f"Failed to fetch conversation scenarios: {response.status} - {error_text}")
                    return None
        except aiohttp.ClientError as e:
            logger.error(f"Client error fetching conversation scenarios: {e}")
            return None
        except Exception as e:
            logger.error(f"Error fetching conversation scenarios: {e}")
            return None

    async def get_conversation_flow(
        self,
        conversation_id: int,
        brand_id: Optional[str] = None,
        use_default: bool = True
    ) -> Optional[Dict[str, Any]]:
        """Fetch conversation flow"""
        try:
            session = await self._get_session()
            if use_default:
                url = f"{self.base_url}/conversation-flow/default"
            else:
                url = f"{self.base_url}/conversation-flow/by-conversation-id/{conversation_id}"
            
            params = []
            if brand_id:
                params.append(f"brandId={brand_id}")
            if conversation_id is not None and not use_default:
                params.append(f"conversationId={conversation_id}")
            
            if params:
                url += f"?{'&'.join(params)}" if "?" not in url else f"&{'&'.join(params)}"
            
            async with session.get(url) as response:
                text = await response.text()  # Read as text first
                logger.debug(f"Conversation flow - Status: {response.status}, Content-Type: {response.headers.get('Content-Type', 'N/A')}, Body length: {len(text) if text else 0}")
                if response.status == 200:
                    if not text or text.strip() == '' or text.strip() == 'null':
                        logger.warning(f"Empty or null response from conversation flow endpoint. Raw response: '{text[:200]}'")
                        return None
                    try:
                        data = json.loads(text)  # Parse JSON from text
                    except json.JSONDecodeError:
                        logger.warning(f"Invalid JSON response from conversation flow: {text[:100]}")
                        return None
                    
                    if data is None:
                        logger.warning("Null response from conversation flow endpoint")
                        return None
                    if isinstance(data, dict) and "data" in data:
                        return data["data"]
                    return data
                elif response.status == 404:
                    logger.warning(f"Conversation flow for conversation_id {conversation_id} not found")
                    return None
                else:
                    logger.error(f"Failed to fetch conversation flow: {response.status} - {text}")
                    return None
        except Exception as e:
            logger.error(f"Error fetching conversation flow: {e}")
            return None

    async def get_important_rules(
        self,
        conversation_id: int,
        brand_id: Optional[str] = None,
        use_default: bool = True
    ) -> Optional[Dict[str, Any]]:
        """Fetch important rules"""
        try:
            session = await self._get_session()
            if use_default:
                url = f"{self.base_url}/important-rules/default"
            else:
                url = f"{self.base_url}/important-rules/by-conversation-id/{conversation_id}"
            
            params = []
            if brand_id:
                params.append(f"brandId={brand_id}")
            if conversation_id is not None and not use_default:
                params.append(f"conversationId={conversation_id}")
            
            if params:
                url += f"?{'&'.join(params)}" if "?" not in url else f"&{'&'.join(params)}"
            
            async with session.get(url) as response:
                text = await response.text()  # Read as text first
                logger.debug(f"Important rules - Status: {response.status}, Content-Type: {response.headers.get('Content-Type', 'N/A')}, Body length: {len(text) if text else 0}")
                if response.status == 200:
                    if not text or text.strip() == '' or text.strip() == 'null':
                        logger.warning(f"Empty or null response from important rules endpoint. Raw response: '{text[:200]}'")
                        return None
                    try:
                        data = json.loads(text)  # Parse JSON from text
                    except json.JSONDecodeError:
                        logger.warning(f"Invalid JSON response from important rules: {text[:100]}")
                        return None
                    
                    if data is None:
                        logger.warning("Null response from important rules endpoint")
                        return None
                    if isinstance(data, dict) and "data" in data:
                        return data["data"]
                    return data
                elif response.status == 404:
                    logger.warning(f"Important rules for conversation_id {conversation_id} not found")
                    return None
                else:
                    logger.error(f"Failed to fetch important rules: {response.status} - {text}")
                    return None
        except Exception as e:
            logger.error(f"Error fetching important rules: {e}")
            return None

# Global instance
api_client = ConversationApiClient()

