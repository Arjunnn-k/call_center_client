#!/bin/bash

# Conversation Flow Editor Startup Script

echo "🚀 Starting Conversation Flow Editor..."
echo ""

# Check if node_modules exists
if [ ! -d "conversation-flow-editor/node_modules" ]; then
    echo "📦 Installing dependencies (first time only)..."
    cd conversation-flow-editor
    npm install
    cd ..
fi

echo "✨ Launching editor on http://localhost:3002"
echo ""
echo "Press Ctrl+C to stop the editor"
echo ""

cd conversation-flow-editor
npm run dev
