"""
Conversation Loader Module
Handles loading conversation data from various sources
"""

import json
import logging
import os
from typing import Dict, Any, Optional
from pathlib import Path

from .script_manager import ScriptManager
from .scenario_manager import ScenarioManager
from .variable_manager import VariableManager, CallContext

logger = logging.getLogger(__name__)


class ConversationLoader:
    """Loads and manages conversation data from various sources."""
    
    def __init__(self):
        self.script_manager = ScriptManager()
        self.scenario_manager = ScenarioManager()
        self.variable_manager = VariableManager()
        self.instructions = ""
        self.loaded_from = None
    
    def load_from_file(self, file_path: str) -> bool:
        """Load conversation data from a JSON file."""
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
            
            return self._load_from_data(data, source="file")
            
        except FileNotFoundError:
            logger.error(f"Conversation file not found: {file_path}")
            return False
        except json.JSONDecodeError as e:
            logger.error(f"Error decoding JSON from {file_path}: {e}")
            return False
        except Exception as e:
            logger.error(f"Unexpected error loading {file_path}: {e}")
            return False
    
    def load_from_metadata(self, metadata: Dict[str, Any]) -> bool:
        """Load conversation data from metadata."""
        if 'conversation_data' in metadata:
            return self._load_from_data(metadata['conversation_data'], source="metadata")
        
        # Check if metadata itself contains conversation structure
        if any(key in metadata for key in ['agent_scripts', 'conversation_scenarios', 'instructions']):
            return self._load_from_data(metadata, source="metadata")
        
        logger.warning("No conversation data found in metadata")
        return False
    
    def _load_from_data(self, data: Dict[str, Any], source: str) -> bool:
        """Load conversation data from a dictionary."""
        try:
            # Load instructions
            self.instructions = data.get('instructions', '')
            
            # Load scripts
            scripts_data = data.get('agent_scripts', {})
            if scripts_data:
                self.script_manager.load_scripts(scripts_data)
            else:
                logger.warning("No agent scripts found in data")
                return False
            
            # Load scenarios
            scenarios_data = data.get('conversation_scenarios', [])
            if scenarios_data:
                self.scenario_manager.load_scenarios(scenarios_data)
            else:
                logger.warning("No conversation scenarios found in data")
                return False
            
            self.loaded_from = source
            logger.info(f"Successfully loaded conversation data from {source}")
            return True
            
        except Exception as e:
            logger.error(f"Error loading conversation data from {source}: {e}")
            return False
    
    def get_script(self, script_id: str, variables: Optional[Dict[str, str]] = None) -> str:
        """Get a script with variable substitution."""
        script = self.script_manager.get_script(script_id, variables)
        return self.variable_manager.substitute_variables(script, variables)
    
    def get_scenario(self, scenario_id: str) -> Optional[Any]:
        """Get a scenario by ID."""
        return self.scenario_manager.get_scenario(scenario_id)
    
    def find_scenario_by_intent(self, intent: str) -> Optional[Any]:
        """Find a scenario by customer intent."""
        return self.scenario_manager.find_scenario_by_intent(intent)
    
    def set_call_context(self, context: CallContext) -> None:
        """Set the call context for variable substitution."""
        self.variable_manager.set_context(context)
    
    def update_call_context(self, **kwargs) -> None:
        """Update specific call context fields."""
        self.variable_manager.update_context(**kwargs)
    
    def get_instructions(self, additional_variables: Optional[Dict[str, str]] = None) -> str:
        """Get instructions with variable substitution."""
        return self.variable_manager.substitute_variables(self.instructions, additional_variables)
    
    def validate_data(self) -> Dict[str, Any]:
        """Validate the loaded conversation data."""
        validation_results = {
            'scripts_valid': True,
            'scenarios_valid': True,
            'overall_valid': True,
            'issues': {}
        }
        
        # Validate scripts
        script_issues = self.script_manager.validate_scripts()
        if any(script_issues.values()):
            validation_results['scripts_valid'] = False
            validation_results['issues']['scripts'] = script_issues
        
        # Validate scenarios
        scenario_issues = self.scenario_manager.validate_scenarios(self.script_manager)
        if any(scenario_issues.values()):
            validation_results['scenarios_valid'] = False
            validation_results['issues']['scenarios'] = scenario_issues
        
        validation_results['overall_valid'] = (
            validation_results['scripts_valid'] and 
            validation_results['scenarios_valid']
        )
        
        return validation_results
    
    def get_summary(self) -> Dict[str, Any]:
        """Get a summary of loaded conversation data."""
        return {
            'loaded_from': self.loaded_from,
            'instructions_length': len(self.instructions),
            'script_count': len(self.script_manager.scripts),
            'scenario_count': len(self.scenario_manager.scenarios),
            'script_categories': self.script_manager.get_script_count_by_category(),
            'scenario_categories': self.scenario_manager.get_scenario_count_by_category(),
            'available_variables': len(self.variable_manager.get_all_variables())
        }
