"""
Variable Manager Module
Handles dynamic variable substitution and context management
"""

import logging
from typing import Dict, Any, Optional, List
from dataclasses import dataclass

logger = logging.getLogger(__name__)


@dataclass
class CallContext:
    """Represents the context of a call with customer and vehicle information."""
    customer_name: str = "Customer"
    customer_gender: str = "male"  # "male" or "female"
    phone_number: str = ""
    city: str = "your city"
    
    # Agent information
    agent_name: str = "Agent"
    agent_gender: str = "female"  # "male" or "female"
    
    # Vehicle information
    vehicle_model: str = "Vehicle"
    model_name: str = "Honda Vehicle"
    ex_showroom_price: str = "Price"
    ex_showroom_price_drum: str = "₹75,000"
    ex_showroom_price_disc: str = "₹80,000"
    on_road_price: str = "₹85,000"
    
    # Callback information
    callback_time: str = ""


class VariableManager:
    """Manages variable substitution and context for conversations."""
    
    def __init__(self):
        self.context = CallContext()
        self.custom_variables: Dict[str, str] = {}
    
    def set_context(self, context: CallContext) -> None:
        """Set the call context."""
        self.context = context
        logger.info(f"Context set: {context.customer_name} ({context.customer_gender}) - {context.vehicle_model}")
    
    def update_context(self, **kwargs) -> None:
        """Update specific context fields."""
        for key, value in kwargs.items():
            if hasattr(self.context, key):
                setattr(self.context, key, value)
                logger.debug(f"Updated context: {key} = {value}")
    
    def set_custom_variable(self, name: str, value: str) -> None:
        """Set a custom variable for substitution."""
        self.custom_variables[name] = value
        logger.debug(f"Set custom variable: {name} = {value}")
    
    def get_all_variables(self) -> Dict[str, str]:
        """Get all available variables for substitution."""
        variables = {}
        
        # Add context variables
        variables.update({
            'customer_name': self.context.customer_name,
            'agent_name': self.context.agent_name,
            'agent_gender': self.context.agent_gender,
            'vehicle_model': self.context.vehicle_model,
            'model_name': self.context.model_name,
            'city_name': self.context.city,
            'ex_showroom_price': self.context.ex_showroom_price,
            'ex_showroom_price_drum': self.context.ex_showroom_price_drum,
            'ex_showroom_price_disc': self.context.ex_showroom_price_disc,
            'on_road_price': self.context.on_road_price,
            'callback_time': self.context.callback_time,
        })
        
        # Add gender-based variables
        variables.update(self._get_gender_variables())
        
        # Add custom variables
        variables.update(self.custom_variables)
        
        return variables
    
    def _get_gender_variables(self) -> Dict[str, str]:
        """Get gender-based variables."""
        customer_gender = self.context.customer_gender
        agent_gender = self.context.agent_gender
        
        return {
            'sir_madam': "Sir" if customer_gender == "male" else "Madam",
            'mr_mrs': "Mr." if customer_gender == "male" else "Mrs.",
        }
    
    def substitute_variables(self, text: str, additional_variables: Optional[Dict[str, str]] = None) -> str:
        """Substitute variables in text."""
        variables = self.get_all_variables()
        
        if additional_variables:
            variables.update(additional_variables)
        
        result = text
        for var_name, var_value in variables.items():
            result = result.replace(f"{{{var_name}}}", str(var_value))
        
        return result
    
    def get_missing_variables(self, text: str) -> List[str]:
        """Get list of variables that are referenced but not defined."""
        import re
        
        # Find all variables in the format {variable_name}
        pattern = r'\{([^}]+)\}'
        referenced_vars = set(re.findall(pattern, text))
        
        # Get all available variables
        available_vars = set(self.get_all_variables().keys())
        
        # Find missing variables
        missing_vars = referenced_vars - available_vars
        
        return list(missing_vars)
    
    def validate_text(self, text: str) -> Dict[str, Any]:
        """Validate text for variable substitution issues."""
        missing_vars = self.get_missing_variables(text)
        
        return {
            'has_missing_variables': len(missing_vars) > 0,
            'missing_variables': missing_vars,
            'is_valid': len(missing_vars) == 0
        }
    
    def create_context_from_metadata(self, metadata: Dict[str, Any]) -> CallContext:
        """Create a CallContext from metadata."""
        context = CallContext()
        
        # Extract customer info
        if 'customer_name' in metadata:
            context.customer_name = metadata['customer_name']
        if 'customer_gender' in metadata:
            context.customer_gender = metadata['customer_gender']
        if 'phone_number' in metadata:
            context.phone_number = metadata['phone_number']
        if 'city' in metadata:
            context.city = metadata['city']
        
        # Extract agent info
        if 'agent_name' in metadata:
            context.agent_name = metadata['agent_name']
        if 'agent_gender' in metadata:
            context.agent_gender = metadata['agent_gender']
        
        # Extract vehicle info
        if 'vehicle_model' in metadata:
            context.vehicle_model = metadata['vehicle_model']
            context.model_name = metadata['vehicle_model']
        if 'model_name' in metadata:
            context.model_name = metadata['model_name']
        if 'ex_showroom_price' in metadata:
            context.ex_showroom_price = metadata['ex_showroom_price']
        if 'ex_showroom_price_drum' in metadata:
            context.ex_showroom_price_drum = metadata['ex_showroom_price_drum']
        if 'ex_showroom_price_disc' in metadata:
            context.ex_showroom_price_disc = metadata['ex_showroom_price_disc']
        if 'on_road_price' in metadata:
            context.on_road_price = metadata['on_road_price']
        
        return context
