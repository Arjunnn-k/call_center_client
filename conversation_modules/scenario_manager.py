"""
Scenario Manager Module
Handles conversation scenarios and flow management
"""

import json
import logging
from typing import Dict, List, Optional, Any
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class ConversationStep:
    """Represents a single step in a conversation flow."""
    speaker: str
    agent_script_id: Optional[str] = None
    intent: Optional[str] = None
    customer_utterance: Optional[str] = None


@dataclass
class ConversationScenario:
    """Represents a complete conversation scenario."""
    scenario_id: str
    description: str
    conversation_flow: List[ConversationStep]
    category: str = "other"


class ScenarioManager:
    """Manages conversation scenarios and flow logic."""
    
    def __init__(self):
        self.scenarios: Dict[str, ConversationScenario] = {}
        self.categories: Dict[str, List[str]] = {
            'initial': [],
            'price': [],
            'mileage': [],
            'test_drive': [],
            'exchange': [],
            'future': [],
            'upcoming': [],
            'error': [],
            'availability': [],
            'offers': [],
            'finance': [],
            'callback': [],
            'other': []
        }
    
    def load_scenarios(self, scenarios_data: List[Dict[str, Any]]) -> None:
        """Load scenarios from data and categorize them."""
        self.scenarios = {}
        
        for scenario_data in scenarios_data:
            scenario = self._parse_scenario(scenario_data)
            self.scenarios[scenario.scenario_id] = scenario
            
            # Categorize scenario
            category = self._determine_scenario_category(scenario.scenario_id)
            self.categories[category].append(scenario.scenario_id)
        
        logger.info(f"Loaded {len(self.scenarios)} scenarios across {len([c for c in self.categories.values() if c])} categories")
    
    def _parse_scenario(self, scenario_data: Dict[str, Any]) -> ConversationScenario:
        """Parse a scenario from raw data."""
        conversation_flow = []
        
        for step_data in scenario_data.get('conversation_flow', []):
            step = ConversationStep(
                speaker=step_data.get('speaker', ''),
                agent_script_id=step_data.get('agent_script_id'),
                intent=step_data.get('intent'),
                customer_utterance=step_data.get('customer_utterance')
            )
            conversation_flow.append(step)
        
        return ConversationScenario(
            scenario_id=scenario_data.get('scenario_id', 'UNKNOWN'),
            description=scenario_data.get('scenario_description', ''),
            conversation_flow=conversation_flow
        )
    
    def _determine_scenario_category(self, scenario_id: str) -> str:
        """Determine the category of a scenario based on its ID."""
        scenario_id_upper = scenario_id.upper()
        
        if 'INITIAL' in scenario_id_upper or 'GREETING' in scenario_id_upper:
            return 'initial'
        elif 'PRICE' in scenario_id_upper:
            return 'price'
        elif 'MILEAGE' in scenario_id_upper:
            return 'mileage'
        elif 'TEST_DRIVE' in scenario_id_upper:
            return 'test_drive'
        elif 'EXCHANGE' in scenario_id_upper:
            return 'exchange'
        elif 'FUTURE' in scenario_id_upper:
            return 'future'
        elif 'UPCOMING' in scenario_id_upper:
            return 'upcoming'
        elif 'WRONG' in scenario_id_upper or 'ERROR' in scenario_id_upper:
            return 'error'
        elif 'AVAILABILITY' in scenario_id_upper:
            return 'availability'
        elif 'OFFER' in scenario_id_upper:
            return 'offers'
        elif 'FINANCE' in scenario_id_upper:
            return 'finance'
        elif 'CALLBACK' in scenario_id_upper:
            return 'callback'
        else:
            return 'other'
    
    def get_scenario(self, scenario_id: str) -> Optional[ConversationScenario]:
        """Get a specific scenario by ID."""
        return self.scenarios.get(scenario_id)
    
    def get_scenarios_by_category(self, category: str) -> List[ConversationScenario]:
        """Get all scenarios in a specific category."""
        scenarios = []
        for scenario_id in self.categories.get(category, []):
            scenario = self.scenarios.get(scenario_id)
            if scenario:
                scenarios.append(scenario)
        return scenarios
    
    def find_scenario_by_intent(self, intent: str) -> Optional[ConversationScenario]:
        """Find a scenario that contains a specific customer intent."""
        for scenario in self.scenarios.values():
            for step in scenario.conversation_flow:
                if step.intent == intent:
                    return scenario
        return None
    
    def get_agent_scripts_in_scenario(self, scenario_id: str) -> List[str]:
        """Get all agent script IDs used in a scenario."""
        scenario = self.get_scenario(scenario_id)
        if not scenario:
            return []
        
        scripts = []
        for step in scenario.conversation_flow:
            if step.speaker == 'agent' and step.agent_script_id:
                scripts.append(step.agent_script_id)
        
        return scripts
    
    def get_customer_intents_in_scenario(self, scenario_id: str) -> List[str]:
        """Get all customer intents in a scenario."""
        scenario = self.get_scenario(scenario_id)
        if not scenario:
            return []
        
        intents = []
        for step in scenario.conversation_flow:
            if step.speaker == 'customer' and step.intent:
                intents.append(step.intent)
        
        return intents
    
    def validate_scenarios(self, script_manager) -> Dict[str, List[str]]:
        """Validate scenarios for common issues."""
        issues = {
            'missing_scripts': [],
            'unused_scenarios': [],
            'empty_scenarios': []
        }
        
        # Check for missing scripts
        for scenario_id, scenario in self.scenarios.items():
            for step in scenario.conversation_flow:
                if (step.speaker == 'agent' and 
                    step.agent_script_id and 
                    not script_manager.scripts.get(step.agent_script_id)):
                    issues['missing_scripts'].append(f"{scenario_id}: {step.agent_script_id}")
        
        # Check for empty scenarios
        for scenario_id, scenario in self.scenarios.items():
            if not scenario.conversation_flow:
                issues['empty_scenarios'].append(scenario_id)
        
        return issues
    
    def get_available_categories(self) -> List[str]:
        """Get list of categories that have scenarios."""
        return [cat for cat, scenarios in self.categories.items() if scenarios]
    
    def get_scenario_count_by_category(self) -> Dict[str, int]:
        """Get count of scenarios per category."""
        return {cat: len(scenarios) for cat, scenarios in self.categories.items()}
