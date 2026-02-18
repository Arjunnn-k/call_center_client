#!/usr/bin/env python3
"""
Analyze call transcripts using Google Gemini AI
"""

import os
import pandas as pd
from google import genai
from google.genai import types
import json
from concurrent.futures import ThreadPoolExecutor, as_completed
import logging
import time

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


class CallAnalyzer:
    """Analyze call transcripts using Google Gemini AI"""

    def __init__(self, max_workers=20, api_key=None):
        """
        Initialize the analyzer.

        Args:
            max_workers: Number of threads for parallel processing (default: 20)
            api_key: Google API key (if None, uses environment variable)
        """
        self.max_workers = max_workers
        self.api_key = api_key or os.getenv('GOOGLE_API_KEY')

        if not self.api_key:
            raise ValueError("GOOGLE_API_KEY environment variable not set")

        # Initialize Gemini client
        self.client = genai.Client(api_key=self.api_key)

    def _analyze_single_call(self, idx, transcript):
        """Analyze a single call transcript using Gemini."""
        max_retries = 3

        if not transcript or pd.isna(transcript) or str(transcript).strip() == '':
            return (idx, {
                'quality_assessment': 'No transcript available',
                'improvement_notes': 'Call was not transcribed',
                'agent_score': 0
            })

        for attempt in range(max_retries):
            try:
                prompt = f"""You are analyzing a phone call transcript between an AI agent and a customer. This is a Hindi/English mixed language conversation.

## Call Transcript:
{transcript}

## Your Task:
Analyze this call transcript and provide a comprehensive evaluation of the AI agent's performance.

## Analysis Required:

1. **Quality Assessment**:
   - How well did the conversation flow?
   - Did the agent understand the customer?
   - Was the customer engaged or did they hang up?
   - Any technical issues (audio problems, disconnections)?

2. **Improvement Notes**:
   - What could the agent have done better?
   - Were there missed opportunities?
   - Any awkward moments or confusion?
   - Suggestions for better handling

3. **Agent Performance Score (0-10)**:
   - 0-2: Poor performance (call failed, no conversation, technical issues)
   - 3-4: Below average (agent struggled, customer frustrated)
   - 5-6: Average (basic conversation, some issues)
   - 7-8: Good (smooth conversation, minor issues)
   - 9-10: Excellent (natural conversation, all objectives met)

**Respond in this exact JSON format:**
{{
    "quality_assessment": "<2-3 sentences about overall call quality>",
    "improvement_notes": "<2-3 specific suggestions for improvement>",
    "agent_score": <number 0-10>
}}"""

                response = self.client.models.generate_content(
                    model='gemini-2.0-flash-exp',
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.1,
                        response_mime_type='application/json'
                    )
                )

                result = json.loads(response.text)

                # Validate result has required fields
                if not all(k in result for k in ['quality_assessment', 'improvement_notes', 'agent_score']):
                    raise ValueError("Missing required fields in response")

                logger.info(f"[{idx+1}] ✓ Analysis complete (Score: {result['agent_score']}/10)")
                return (idx, result)

            except json.JSONDecodeError as e:
                logger.warning(f"[{idx+1}] JSON decode error on attempt {attempt+1}: {e}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                return (idx, {
                    'quality_assessment': 'Analysis failed',
                    'improvement_notes': f'JSON parsing error: {str(e)}',
                    'agent_score': 0
                })
            except Exception as e:
                logger.error(f"[{idx+1}] Attempt {attempt+1}/{max_retries} failed: {str(e)}")
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)
                    continue
                return (idx, {
                    'quality_assessment': 'Analysis error',
                    'improvement_notes': f'Error: {str(e)}',
                    'agent_score': 0
                })

    def analyze_excel(self, excel_path, transcript_column='transcript', output_path=None, limit=None):
        """
        Analyze all transcripts in an Excel file.

        Args:
            excel_path: Path to Excel file with transcripts
            transcript_column: Name of column containing transcripts (default: 'transcript')
            output_path: Path to save output Excel (default: adds '_analyzed' to input name)
            limit: Maximum number of calls to analyze (default: None = all)

        Returns:
            DataFrame with analysis results
        """
        logger.info(f"Reading Excel file: {excel_path}")
        df = pd.read_excel(excel_path)

        if transcript_column not in df.columns:
            logger.error(f"Column '{transcript_column}' not found in Excel file")
            return None

        logger.info(f"Total calls in Excel: {len(df)}")

        # Apply limit if specified
        if limit:
            df = df.head(limit)
            logger.info(f"Limited to first {limit} calls")

        # Initialize analysis columns
        df['quality_assessment'] = None
        df['improvement_notes'] = None
        df['agent_score'] = None

        # Get transcripts to analyze
        transcripts = df[transcript_column].tolist()
        total = len(transcripts)

        logger.info(f"Starting analysis of {total} calls with {self.max_workers} threads...")
        logger.info("="*80)

        # Parallel processing
        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(self._analyze_single_call, idx, transcript): idx
                for idx, transcript in enumerate(transcripts)
            }

            completed = 0
            for future in as_completed(futures):
                idx, analysis = future.result()
                if analysis:
                    df.at[idx, 'quality_assessment'] = analysis.get('quality_assessment', '')
                    df.at[idx, 'improvement_notes'] = analysis.get('improvement_notes', '')
                    df.at[idx, 'agent_score'] = analysis.get('agent_score', 0)
                completed += 1

                if completed % 10 == 0 or completed == total:
                    logger.info(f"Progress: {completed}/{total} completed ({(completed/total*100):.1f}%)")

        # Calculate statistics
        valid_scores = df[df['agent_score'].notna() & (df['agent_score'] > 0)]['agent_score']
        avg_score = valid_scores.mean() if len(valid_scores) > 0 else 0

        logger.info("="*80)
        logger.info(f"✅ Analysis complete!")
        logger.info(f"   Average agent score: {avg_score:.2f}/10")
        logger.info(f"   Analyzed calls: {len(valid_scores)}/{total}")

        # Score distribution
        if len(valid_scores) > 0:
            score_dist = {
                'Excellent (9-10)': len(valid_scores[valid_scores >= 9]),
                'Good (7-8)': len(valid_scores[(valid_scores >= 7) & (valid_scores < 9)]),
                'Average (5-6)': len(valid_scores[(valid_scores >= 5) & (valid_scores < 7)]),
                'Below Avg (3-4)': len(valid_scores[(valid_scores >= 3) & (valid_scores < 5)]),
                'Poor (0-2)': len(valid_scores[valid_scores < 3])
            }
            logger.info(f"   Score distribution: {score_dist}")

        # Save output
        if output_path is None:
            base_name = os.path.splitext(excel_path)[0]
            output_path = f"{base_name}_analyzed.xlsx"

        df.to_excel(output_path, index=False, engine='openpyxl')
        logger.info(f"💾 Saved to Excel: {output_path}")

        # Also save CSV backup
        csv_backup = output_path.replace('.xlsx', '.csv')
        df.to_csv(csv_backup, index=False)
        logger.info(f"💾 CSV backup saved: {csv_backup}")

        return df


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Analyze call transcripts using Google Gemini')
    parser.add_argument('--input', '-i', type=str,
                       default='data/calls_with_formatted_duration_transcribed.xlsx',
                       help='Input Excel file path with transcripts')
    parser.add_argument('--output', '-o', type=str, default=None,
                       help='Output Excel file path (default: input_analyzed.xlsx)')
    parser.add_argument('--transcript-column', type=str, default='transcript',
                       help='Name of column containing transcripts (default: transcript)')
    parser.add_argument('--limit', '-l', type=int, default=None,
                       help='Maximum number of calls to analyze (default: all)')
    parser.add_argument('--workers', '-w', type=int, default=20,
                       help='Number of parallel workers (default: 20)')
    parser.add_argument('--api-key', type=str, default=None,
                       help='Google API key (default: from env)')

    args = parser.parse_args()

    try:
        # Create analyzer
        analyzer = CallAnalyzer(max_workers=args.workers, api_key=args.api_key)

        # Run analysis
        df = analyzer.analyze_excel(
            excel_path=args.input,
            transcript_column=args.transcript_column,
            output_path=args.output,
            limit=args.limit
        )

        if df is not None:
            print("\n" + "="*80)
            print("ANALYSIS SUMMARY")
            print("="*80)
            print(f"Total calls analyzed: {len(df)}")
            valid_scores = df[df['agent_score'].notna() & (df['agent_score'] > 0)]
            if len(valid_scores) > 0:
                print(f"Average score: {valid_scores['agent_score'].mean():.2f}/10")
                print(f"Highest score: {valid_scores['agent_score'].max()}/10")
                print(f"Lowest score: {valid_scores['agent_score'].min()}/10")
            print("="*80)

    except ValueError as e:
        logger.error(f"Configuration error: {e}")
        print("\nPlease set the GOOGLE_API_KEY environment variable:")
        print("  export GOOGLE_API_KEY='your-api-key-here'")
        exit(1)
    except Exception as e:
        logger.error(f"Unexpected error: {e}")
        import traceback
        traceback.print_exc()
        exit(1)
