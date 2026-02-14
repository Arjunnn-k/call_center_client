Run the agent:
  source venv/bin/activate
  python3 agent.py dev

Call a number:

lk dispatch create \
  --new-room \
  --agent-name outbound-caller \
  --metadata '{
    "phone_number": "+919358214529",
    "dial_info": {
      "name": "Hitesh",
      "gender": "male"
    },
    "vehicle_info": {
      "model": "Honda Shine",
      "price": "₹85000"
    }
  }'

9871900638
"phone_number": "+919358214529",

Anirudh: 8800110602
Kartik: 9549887799
Sunish Sir:+919871900638