"""
Conversation Manager Module

Handles:
- Loading conversation data from files or metadata
- Script retrieval with variable substitution
- Scenario matching by intent
"""

import os
import json
import logging
from typing import Dict, Any, Optional

logger = logging.getLogger("outbound-caller.conversation_manager")


class ConversationManager:
    """Manages conversation data, loading from local conversation.json file with metadata fallback support."""

    def __init__(self):
        self.conversation_data = None
        self.conversation_source = None

    async def get_conversation_data(
        self, metadata: Dict[str, Any] = None
    ) -> Optional[Dict[str, Any]]:
        """
        Loads conversation data, prioritizing metadata over file
        """
        # First, try to create conversation data from metadata
        if metadata:
            metadata_data = self._load_from_metadata(metadata)
            if metadata_data:
                self.conversation_data = metadata_data
                self.conversation_source = "metadata"
                logger.info("Successfully loaded conversation data from metadata")
                return self.conversation_data

        # If metadata doesn't work, try to load from file
        file_data = self._load_from_file()
        if file_data:
            # Check if file has required structure
            if self._has_required_structure(file_data):
                self.conversation_data = file_data
                self.conversation_source = "file"
                logger.info("Loaded conversation data from conversation.json file")
                return self.conversation_data
            else:
                logger.warning("File exists but missing required structure, will create from metadata")

        # If we have metadata but no file or incomplete file, create minimal structure
        if metadata:
            self.conversation_data = self._create_minimal_conversation_data(metadata)
            self.conversation_source = "metadata_created"
            logger.info("Created minimal conversation data from metadata")
            return self.conversation_data

        # If all methods fail
        logger.critical(
            "Could not load conversation data from file or metadata. The agent cannot run."
        )
        self.conversation_data = None
        return None

    def _load_from_metadata(self, metadata: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if "conversation_data" in metadata:
            return metadata.get("conversation_data")
        # Check if the metadata itself contains the conversation structure
        if any(
            key in metadata
            for key in ["agent_info", "dial_info", "conversation_scenarios"]
        ):
            return metadata
        return None

    def _has_required_structure(self, data: Dict[str, Any]) -> bool:
        """Check if the loaded data has the required structure for the agent."""
        required_keys = ["agent_info", "dial_info", "vehicle_info", "agent_response_scripts"]
        return all(key in data for key in required_keys)

    def _create_minimal_conversation_data(self, metadata: Dict[str, Any]) -> Dict[str, Any]:
        """Create minimal conversation data structure from metadata."""
        # Extract data from metadata
        phone_number = metadata.get("phone_number", "")
        dial_info = metadata.get("dial_info", {})
        vehicle_info = metadata.get("vehicle_info", {})

        # Create minimal structure
        conversation_data = {
            "agent_info": {
                "name": "Priya",
                "gender": "female",
                "company": "Honda two-wheelers"
            },
            "dial_info": {
                "name": dial_info.get("name", "Customer"),
                "gender": dial_info.get("gender", "male"),
                "phone_number": phone_number
            },
            "vehicle_info": {
                "model": vehicle_info.get("model", "Honda Shine"),
                "price": vehicle_info.get("price", "₹85000")
            },
            "conversation_scenarios": [],
            "agent_response_scripts": {
                "GREETING_PERMISSION": {
                    "hi-en": "Namaste, main Honda two-wheelers se Priya bol rahi hoon. Ye call aapki online inquiry ke baare mein hai, kya ye sahi samay hoga baat karne ke liye?",
                    "en-US": "Hello, this is Priya from Honda two-wheelers. I'm calling regarding your online inquiry. Is this a good time to talk?"
                },
                "CONFIRM_NAME": {
                    "hi-en": "Thank you. {sir_madam}, kya aap bata sakte hai ki meri baat {customer_name} ji se ho rahi hai?",
                    "en-US": "Thank you. {sir_madam}, can you confirm that I'm speaking with {customer_name}?"
                },
                "CONFIRM_INQUIRY_AND_PROBE": {
                    "hi-en": "Thank you {mr_mrs} {customer_name}. Aapne hamari website par Honda {model_name} ke liye inquiry ki thi. Main aapki iske baare mein kaise help kar sakti hoon – kya aap price, features, ya test drive booking ke baare mein janna chahenge?",
                    "en-US": "Thank you {mr_mrs} {customer_name}. You made an inquiry about Honda {model_name} on our website. How can I help you – would you like to know about price, features, or test drive booking?"
                },
                "HANDLE_PRICE_QUERY": {
                    "hi-en": "{model_name} ka ex-showroom price, drum variant ke liye 78000 hai aur disc variant ke liye almost 81000 hai, on-road price jaan ne ke liye kya aap mujhe apni city bata sakte hain?",
                    "en-US": "The ex-showroom price for {model_name} is 78000 for drum variant and almost 81000 for disc variant. To know the on-road price, can you tell me your city?"
                },
                "HANDLE_ONROAD_PRICE_QUERY": {
                    "hi-en": "Sir {city_name} mein {model_name} ka on-road price lagbhag {on_road_price} hai, iss price mein variation ho sakti hai, main aapke nazdeeki showroom se callback arrange kar deti hoon, woh apko exact on-road price bata denge. Kya main arrange kar doon?",
                    "en-US": "Sir, in {city_name} the on-road price for {model_name} is approximately {on_road_price}, there might be variations in this price. I can arrange a callback from your nearest showroom, they will give you the exact on-road price. Should I arrange it?"
                },
                "HANDLE_MILEAGE_QUERY": {
                    "hi-en": "Mileage kaafi cheezon par depend karta hai jaise road condition, traffic, aur aap gaadi kaise chalate hain. Lekin Honda ki sabhi gaadiyon mein PGMFI technology hai jo mileage aur performance ka best combination deti hai.",
                    "en-US": "Mileage depends on many factors like road conditions, traffic, and how you drive the vehicle. But all Honda vehicles have PGMFI technology which gives the best combination of mileage and performance."
                },
                "HANDLE_TEST_DRIVE_REQUEST": {
                    "hi-en": "Bilkul, {sir_madam}. Test drive arrange ho jayegi. Main aapke nazdeeki showroom se callback arrange kar deti hoon, woh aapko test drive ki availability ke baare mein bata denge. Kya main arrange kar doon?",
                    "en-US": "Absolutely, {sir_madam}. Test drive can be arranged. I'll arrange a callback from your nearest showroom, they will tell you about test drive availability. Should I arrange it?"
                },
                "HANDLE_EXCHANGE_QUERY": {
                    "hi-en": "Haanji, aap apni purani two-wheeler exchange kar sakte hain. Aap apne nazdeeki dealership par jaakar best valuation le sakte hain. Main aapke nazdeeki dealership se callback arrange kar sakti hoon agar aap chahein.",
                    "en-US": "Yes, you can exchange your old two-wheeler. You can get the best valuation at your nearest dealership. I can arrange a callback from your nearest dealership if you want."
                },
                "HANDLE_FUTURE_PURCHASE": {
                    "hi-en": "Koi baat nahi {sir_madam}. Main samajh sakti hoon. Main aapko bata doon ki is mahine kuch shaandaar offers chal rahe hain. Agar aap chahein toh main aapke showroom se callback arrange kar sakti hoon, woh aapko offers ke baare mein bata denge.",
                    "en-US": "No problem {sir_madam}. I understand. Let me tell you that this month some amazing offers are running. If you want, I can arrange a callback from your showroom, they will tell you about the offers."
                },
                "CONNECT_TO_DEALERSHIP_PROMPT": {
                    "hi-en": "Is baare mein aage ki jaankari ke liye, main aapke nazdeeki showroom se callback arrange kar sakti hoon. Kya main arrange kar doon?",
                    "en-US": "For further information about this, I can arrange a callback from your nearest showroom. Should I arrange it?"
                },
                "HANDLE_UPCOMING_MODEL_QUERY": {
                    "hi-en": "{sir_madam}, naye model ki jaankari sabse pehle hamari official website hondatwowheelersindia.com par aati hai. Aap humein social media par bhi follow kar sakte hain. Abhi ke liye, kya main aapko hamare maujooda models mein se kisi ke baare mein bata sakti hoon?",
                    "en-US": "{sir_madam}, information about new models comes first on our official website hondatwowheelersindia.com. You can also follow us on social media. For now, can I tell you about any of our current models?"
                },
                "HANDLE_WRONG_PERSON": {
                    "hi-en": "Maaf kijiye, lagta hai galat number lag gaya hai. Inquiry {customer_name} ji ke naam se thi. Takleef ke liye khed hai. Dhanyawaad.",
                    "en-US": "Sorry, it seems like the wrong number was dialed. The inquiry was in the name of {customer_name}. Sorry for the trouble. Thank you."
                },
                "HANDLE_AVAILABILITY_COLOR_QUERY": {
                    "hi-en": "Gaadi ki availability aur color options ke liye, main aapke dealership se callback arrange kar deti hoon. Unke paas iski sabse aachi jaankari hogi.",
                    "en-US": "For vehicle availability and color options, I'll arrange a callback from your dealership. They will have the best information about this."
                },
                "HANDLE_OFFER_QUERY": {
                    "hi-en": "Offers ke baare mein jaankari ke liye, main aapke showroom se callback arrange kar sakti hoon. Woh aapko current offers ke baare mein sabse aachi jaankari de payenge.",
                    "en-US": "For information about offers, I can arrange a callback from your showroom. They will give you the best information about current offers."
                },
                "HANDLE_FINANCE_EMI_QUERY": {
                    "hi-en": "Down payment aur EMI ki jaankari ke liye, aapke nazdeeki dealership best point of contact hoga. Kya main arrange kar doon?",
                    "en-US": "For down payment and EMI information, your nearest dealership will be the best point of contact. Should I arrange it?"
                },
                "REQUEST_CALLBACK_TIME": {
                    "hi-en": "Koi baat nahi {sir_madam}. Main aapko kab call back kar sakti hoon? Aap apna convenient time bata dijiye, main ussi samay par call kar lungi.",
                    "en-US": "No problem {sir_madam}. When can I call you back? Please tell me your convenient time, I'll call you at that time."
                },
                "CONFIRM_CALLBACK_TIME": {
                    "hi-en": "Theek hai {sir_madam}, main aapko [provided time] par call back karungi. Kya ye sahi rahega? Agar haan, toh aapka din shubh ho, dhanyawaad!",
                    "en-US": "Okay {sir_madam}, I'll call you back at [provided time]. Is this correct? If yes, have a good day, thank you!"
                },
                "HANDLE_VAGUE_TIME": {
                    "hi-en": "Theek hai {sir_madam}, shaam mein kis exact time par? (e.g., 5 baje, 6 baje?) Main confirm kar leti hoon.",
                    "en-US": "Okay {sir_madam}, what exact time in the evening? (e.g., 5 PM, 6 PM?) Let me confirm."
                },
                "PROBE_GENERIC_INTEREST": {
                    "hi-en": "Samajh gayi sir. Kya aap abhi koi bhi two-wheeler lene ka plan kar rahe hain?",
                    "en-US": "Understood sir. Are you planning to buy any two-wheeler right now?"
                },
                "CLOSING_NO_INTEREST": {
                    "hi-en": "Theek hai sir. Humein apna samay dene ke liye dhanyawaad. Have a nice day!",
                    "en-US": "Okay sir. Thank you for giving us your time. Have a nice day!"
                },
                "CONFIRMATION_THANKS": {
                    "hi-en": "Dhanyawaad confirm karne ke liye.",
                    "en-US": "Thank you for confirming."
                },
                "APOLOGY_ASK_NAME": {
                    "hi-en": "Maaf kijiye. Kya aap apna naam bata sakte hain please?",
                    "en-US": "Sorry. Can you please tell me your name?"
                },
                "HANDLE_WRONG_BRAND": {
                    "hi-en": "Maaf kijiye, main sirf Honda two-wheelers ke liye hi jaankari de sakti hoon. Agar aap chahe toh main aapki details re-confirm kar sakti hoon.",
                    "en-US": "Sorry, I can only provide information about Honda two-wheelers. If you want, I can re-confirm your details."
                },
                "PROMPT_FURTHER_ASSISTANCE": {
                    "hi-en": "Aur kuch hai jismein main aapki madad kar sakti hoon?",
                    "en-US": "Is there anything else I can help you with?"
                },
                "FINAL_CLOSING": {
                    "hi-en": "Okay {sir_madam}, Honda ko apna samay dene ke liye dhanyawaad. Aapka din shubh ho.",
                    "en-US": "Okay {sir_madam}, thank you for giving Honda your time. Have a good day."
                },
                "ERROR_TECHNICAL_ISSUE": {
                    "hi-en": "Maaf kijiye, mujhe technical issue aa raha hai. Kya main aapko thoda ruk kar call back kar sakti hoon?",
                    "en-US": "Sorry, I'm facing a technical issue. Can I call you back after a while?"
                },
                "ERROR_CANNOT_HEAR": {
                    "hi-en": "Maaf kijiye, main aapki baat sahi se sun nahi payi. Kya aap please phir se bata sakte hain?",
                    "en-US": "Sorry, I couldn't hear you properly. Can you please repeat?"
                },
                "HANGUP_CALL": {
                    "hi-en": "Thank you {sir_madam}, aapka din shubh rahe. Honda two-wheelers ko choose karne ke liye dhanyavaad!",
                    "en-US": "Thank you {sir_madam}, have a good day. Thank you for choosing Honda two-wheelers!"
                },
                "DEALERSHIP_FOUND_RESPONSE": {
                    "hi-en": "Aapke area mein {dealership_name} hai, address hai {dealership_address}, {dealership_city}. Unse contact kar sakte hain.",
                    "en-US": "In your area there is {dealership_name}, address is {dealership_address}, {dealership_city}. You can contact them."
                },
                "DEALERSHIP_FOUND_BY_CITY_RESPONSE": {
                    "hi-en": "{city} mein {dealership_name} hai, address hai {dealership_address}. Unse contact kar sakte hain.",
                    "en-US": "In {city} there is {dealership_name}, address is {dealership_address}. You can contact them."
                },
                "DEALERSHIP_NOT_FOUND_RESPONSE": {
                    "hi-en": "Maaf kijiye, {city} mein koi dealership nahi mila. Kya aap koi aur city try kar sakte hain?",
                    "en-US": "Sorry, no dealership found in {city}. Can you try another city?"
                },
                "REQUEST_CITY_FALLBACK": {
                    "hi-en": "Maaf kijiye, {pincode} ke liye dealership nahi mila. Kya aap apni city bata sakte hain?",
                    "en-US": "Sorry, no dealership found for {pincode}. Can you tell me your city?"
                }
            }
        }

        return conversation_data

    def _load_from_file(self, file_path: str = None) -> Optional[Dict[str, Any]]:
        file_path = file_path or os.getenv("CONVERSATION_FILE", "conversation.json")
        try:
            with open(file_path, "r", encoding="utf-8") as f:
                logger.info(f"Successfully loaded conversation data from {file_path}")
                return json.load(f)
        except FileNotFoundError:
            logger.error(f"Configuration file not found at path: {file_path}")
        except json.JSONDecodeError as e:
            logger.error(
                f"Error decoding JSON from configuration file {file_path}: {e}"
            )
        except Exception as e:
            logger.error(f"An unexpected error occurred while reading {file_path}: {e}")
        return None

    def _merge_conversation_data(
        self, base_data: Dict[str, Any], override_data: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Merges two dictionaries, with override_data taking precedence."""
        merged = base_data.copy()
        for key, value in override_data.items():
            if (
                isinstance(value, dict)
                and key in merged
                and isinstance(merged[key], dict)
            ):
                merged[key].update(value)
            else:
                merged[key] = value
        return merged

    def get_agent_script(
        self, script_id: str, language: str = "hi-en", variables: Dict[str, str] = None
    ) -> str:
        """Gets a specific agent script, substituting variables."""
        scripts = self.conversation_data.get("agent_response_scripts", {})
        script_data = scripts.get(script_id, {})

        if language not in script_data:
            language = next(iter(script_data.keys()), "hi-en")

        message = script_data.get(
            language, f"Script '{script_id}' not found for language '{language}'"
        )

        if variables:
            for var_name, var_value in variables.items():
                message = message.replace(f"{{{var_name}}}", str(var_value))
        return message

    def find_scenario_by_intent(self, intent: str) -> Optional[Dict[str, Any]]:
        """Finds a conversation scenario that contains a specific customer intent."""
        scenarios = self.conversation_data.get("conversation_scenarios", [])
        for scenario in scenarios:
            for step in scenario.get("conversation_flow", []):
                if step.get("intent") == intent:
                    return scenario
        return None
