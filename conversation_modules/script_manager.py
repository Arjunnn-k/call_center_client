"""
Script Manager Module
Handles loading, categorization, and retrieval of agent scripts
"""

import json
import logging
from typing import Dict, List, Optional, Any
from pathlib import Path

logger = logging.getLogger(__name__)


class ScriptManager:
    """Manages agent scripts with categorization and retrieval capabilities."""
    
    def __init__(self):
        self.scripts: Dict[str, str] = {}
        self.categories: Dict[str, List[str]] = {
            'greeting': [],
            'confirmation': [],
            'price': [],
            'test_drive': [],
            'exchange': [],
            'future_purchase': [],
            'upcoming_model': [],
            'availability': [],
            'offers': [],
            'finance': [],
            'callback': [],
            'error': [],
            'closing': [],
            'other': []
        }
    
    def load_scripts(self, scripts_data: Dict[str, str]) -> None:
        """Load scripts from data and categorize them."""
        self.scripts = scripts_data.copy()
        self._categorize_scripts()
        logger.info(f"Loaded {len(self.scripts)} scripts across {len([c for c in self.categories.values() if c])} categories")
    
    def _categorize_scripts(self) -> None:
        """Categorize scripts based on their IDs."""
        for script_id in self.scripts.keys():
            category = self._determine_category(script_id)
            self.categories[category].append(script_id)
    
    def _determine_category(self, script_id: str) -> str:
        """Determine the category of a script based on its ID."""
        script_id_upper = script_id.upper()
        
        if 'GREETING' in script_id_upper or 'PERMISSION' in script_id_upper:
            return 'greeting'
        elif 'CONFIRM' in script_id_upper:
            return 'confirmation'
        elif 'PRICE' in script_id_upper:
            return 'price'
        elif 'TEST_DRIVE' in script_id_upper:
            return 'test_drive'
        elif 'EXCHANGE' in script_id_upper:
            return 'exchange'
        elif 'FUTURE' in script_id_upper:
            return 'future_purchase'
        elif 'UPCOMING' in script_id_upper:
            return 'upcoming_model'
        elif 'AVAILABILITY' in script_id_upper or 'COLOR' in script_id_upper:
            return 'availability'
        elif 'OFFER' in script_id_upper:
            return 'offers'
        elif 'FINANCE' in script_id_upper or 'EMI' in script_id_upper:
            return 'finance'
        elif 'CALLBACK' in script_id_upper or 'REQUEST' in script_id_upper:
            return 'callback'
        elif 'ERROR' in script_id_upper:
            return 'error'
        elif 'CLOSING' in script_id_upper or 'FINAL' in script_id_upper or 'NO_MORE' in script_id_upper:
            return 'closing'
        else:
            return 'other'
    
    def get_script(self, script_id: str, variables: Optional[Dict[str, str]] = None) -> str:
        """Get a script with optional variable substitution."""
        script = self.scripts.get(script_id, f"Script '{script_id}' not found")
        
        if variables:
            for var_name, var_value in variables.items():
                script = script.replace(f"{{{var_name}}}", str(var_value))
        
        return script
    
    def get_scripts_by_category(self, category: str) -> Dict[str, str]:
        """Get all scripts in a specific category."""
        category_scripts = {}
        for script_id in self.categories.get(category, []):
            category_scripts[script_id] = self.scripts.get(script_id, "")
        return category_scripts
    
    def get_available_categories(self) -> List[str]:
        """Get list of categories that have scripts."""
        return [cat for cat, scripts in self.categories.items() if scripts]
    
    def get_script_count_by_category(self) -> Dict[str, int]:
        """Get count of scripts per category."""
        return {cat: len(scripts) for cat, scripts in self.categories.items()}
    
    def search_scripts(self, query: str) -> List[str]:
        """Search for scripts containing a query string."""
        query_lower = query.lower()
        matching_scripts = []
        
        for script_id, script_content in self.scripts.items():
            if (query_lower in script_id.lower() or 
                query_lower in script_content.lower()):
                matching_scripts.append(script_id)
        
        return matching_scripts
    
    def validate_scripts(self) -> Dict[str, List[str]]:
        """Validate scripts for common issues."""
        issues = {
            'missing_variables': [],
            'unused_variables': [],
            'empty_scripts': []
        }
        
        # Check for empty scripts
        for script_id, script_content in self.scripts.items():
            if not script_content.strip():
                issues['empty_scripts'].append(script_id)
        
        return issues
