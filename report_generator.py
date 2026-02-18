"""
Excel Report Generator

This module provides functionality to load Excel files and perform report operations.
"""

import os
import pandas as pd
import logging
import requests
import tempfile
from typing import Optional, Dict, Any, List
from pathlib import Path
import mutagen
from concurrent.futures import ThreadPoolExecutor, as_completed
from elevenlabs import ElevenLabs
import json
from openai import OpenAI

logger = logging.getLogger("report-generator")
logger.setLevel(logging.INFO)
handler = logging.StreamHandler()
handler.setFormatter(logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s"))
logger.addHandler(handler)


class ReportGenerator:
    """Handles Excel file loading and report generation operations."""

    # Default number of threads for parallel operations
    DEFAULT_WORKERS = 20

    def __init__(self, excel_path: Optional[str] = None, max_workers: int = 20):
        """
        Initialize the ReportGenerator.

        Args:
            excel_path: Optional path to Excel file. Can also be set later via load_excel()
            max_workers: Number of threads to use for parallel operations (default: 20)
        """
        self.excel_path: Optional[str] = excel_path
        self.df: Optional[pd.DataFrame] = None
        self.sheets: Dict[str, pd.DataFrame] = {}
        self.loaded = False
        self.max_workers = max_workers

    def _parallel_process(self, items: List, process_func, desc: str = "Processing") -> List:
        """
        Generic parallel processing method that divides data into equal parts for each thread.

        Args:
            items: List of items to process
            process_func: Function to call for each item. Should accept (idx, item) and return (idx, result)
            desc: Description for logging

        Returns:
            List of results in original order
        """
        total = len(items)
        results = [None] * total

        logger.info(f"🚀 {desc}: {total} items with {self.max_workers} threads ({total // self.max_workers} items per thread)")

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {
                executor.submit(process_func, idx, item): idx
                for idx, item in enumerate(items)
            }

            completed = 0
            for future in as_completed(futures):
                idx, result = future.result()
                results[idx] = result
                completed += 1
                if completed % 50 == 0 or completed == total:
                    logger.info(f"Progress: {completed}/{total} completed ({(completed/total*100):.1f}%)")

        return results

    def load_excel(
        self,
        excel_path: Optional[str] = None,
        sheet_name: Optional[str] = None,
        header: int = 0,
        **kwargs
    ) -> bool:
        """
        Load an Excel file from the specified path.
        
        Args:
            excel_path: Path to the Excel file. If None, uses self.excel_path
            sheet_name: Name of sheet to load. If None, loads all sheets.
                       Can be: None (all), sheet name (str), or sheet index (int)
            header: Row to use as column names (0-indexed). Default is 0.
            **kwargs: Additional arguments to pass to pd.read_excel()
            
        Returns:
            True if loaded successfully, False otherwise
            
        Example:
            # Load single sheet
            generator.load_excel("data/report.xlsx", sheet_name="Sheet1")
            
            # Load all sheets
            generator.load_excel("data/report.xlsx")
        """
        if excel_path is None:
            excel_path = self.excel_path

        if excel_path is None:
            logger.error("No Excel path provided")
            return False

        # Convert to Path object for better handling
        excel_path = Path(excel_path)

        if not excel_path.exists():
            logger.error(f"Excel file not found: {excel_path}")
            return False

        try:
            logger.info(f"Loading Excel file: {excel_path}")

            if sheet_name is None:
                # Load all sheets
                excel_file = pd.ExcelFile(excel_path)
                self.sheets = {}
                for sheet in excel_file.sheet_names:
                    logger.info(f"  Loading sheet: {sheet}")
                    self.sheets[sheet] = pd.read_excel(
                        excel_file,
                        sheet_name=sheet,
                        header=header,
                        **kwargs
                    )
                    logger.info(f"    Loaded {len(self.sheets[sheet])} rows, {len(self.sheets[sheet].columns)} columns")

                # Set main dataframe to first sheet
                if self.sheets:
                    first_sheet = list(self.sheets.keys())[0]
                    self.df = self.sheets[first_sheet]
                    logger.info(f"  Main dataframe set to sheet: {first_sheet}")
            else:
                # Load specific sheet
                self.df = pd.read_excel(
                    excel_path,
                    sheet_name=sheet_name,
                    header=header,
                    **kwargs
                )
                self.sheets[sheet_name] = self.df
                logger.info(f"  Loaded {len(self.df)} rows, {len(self.df.columns)} columns from sheet: {sheet_name}")

            self.excel_path = str(excel_path)
            self.loaded = True
            logger.info("✅ Excel file loaded successfully")
            return True

        except Exception as e:
            logger.error(f"❌ Failed to load Excel file: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False

    def get_sheet(self, sheet_name: str) -> Optional[pd.DataFrame]:
        """
        Get a specific sheet from loaded Excel file.
        
        Args:
            sheet_name: Name of the sheet to retrieve
            
        Returns:
            DataFrame if sheet exists, None otherwise
        """
        if not self.loaded:
            logger.warning("No Excel file loaded yet")
            return None

        if sheet_name in self.sheets:
            return self.sheets[sheet_name]
        else:
            logger.warning(f"Sheet '{sheet_name}' not found. Available sheets: {list(self.sheets.keys())}")
            return None

    def get_info(self) -> Dict[str, Any]:
        """
        Get information about the loaded Excel file.
        
        Returns:
            Dictionary with file info (path, sheets, shape, columns, etc.)
        """
        if not self.loaded:
            return {"status": "not_loaded"}

        info = {
            "excel_path": self.excel_path,
            "loaded": self.loaded,
            "sheets": list(self.sheets.keys()),
            "main_sheet_shape": self.df.shape if self.df is not None else None,
            "main_sheet_columns": list(self.df.columns) if self.df is not None else None,
        }

        # Add info for each sheet
        for sheet_name, df in self.sheets.items():
            info[f"sheet_{sheet_name}"] = {
                "rows": len(df),
                "columns": len(df.columns),
                "column_names": list(df.columns),
            }

        return info

    def preview(self, n: int = 5, sheet_name: Optional[str] = None) -> Optional[pd.DataFrame]:
        """
        Preview the first n rows of the data.
        
        Args:
            n: Number of rows to preview (default: 5)
            sheet_name: Name of sheet to preview. If None, uses main dataframe.
            
        Returns:
            DataFrame with first n rows
        """
        if not self.loaded:
            logger.warning("No Excel file loaded yet")
            return None

        df = self.get_sheet(sheet_name) if sheet_name else self.df
        if df is None:
            return None

        return df.head(n)

    def save_report(
        self,
        output_path: str,
        sheet_name: Optional[str] = None,
        **kwargs
    ) -> bool:
        """
        Save the current dataframe or a specific sheet to a new Excel file.
        
        Args:
            output_path: Path where to save the Excel file
            sheet_name: Name of sheet to save. If None, saves main dataframe.
            **kwargs: Additional arguments to pass to df.to_excel()
            
        Returns:
            True if saved successfully, False otherwise
        """
        if not self.loaded:
            logger.error("No Excel file loaded yet")
            return False

        df = self.get_sheet(sheet_name) if sheet_name else self.df
        if df is None:
            logger.error(f"DataFrame not available for sheet: {sheet_name}")
            return False

        try:
            output_path = Path(output_path)
            output_path.parent.mkdir(parents=True, exist_ok=True)

            df.to_excel(output_path, index=False, **kwargs)
            logger.info(f"✅ Report saved to: {output_path}")
            return True

        except Exception as e:
            logger.error(f"❌ Failed to save report: {e}")
            import traceback
            logger.error(traceback.format_exc())
            return False

    # ===================================================================
    #  Add your custom operations below
    # ===================================================================

    def generate_url_column(self, sheet_name: Optional[str] = None) -> bool:
        """
        Generate a new 'url' column by concatenating base URL with room value.

        Formula: url = "https://91w.s3.ap-south-1.amazonaws.com/aicaller/" + room + ".ogg"

        Args:
            sheet_name: Name of sheet to modify. If None, uses main dataframe.

        Returns:
            True if successful, False otherwise
        """
        if not self.loaded:
            logger.error("No Excel file loaded yet")
            return False

        df = self.get_sheet(sheet_name) if sheet_name else self.df
        if df is None:
            return False

        if 'room' not in df.columns:
            logger.error("'room' column not found in the data")
            return False

        base_url = "https://91w.s3.ap-south-1.amazonaws.com/aicaller/"
        df['url'] = base_url + df['room'].astype(str) + ".ogg"

        # Update the main dataframe reference
        if sheet_name:
            self.sheets[sheet_name] = df
        else:
            self.df = df
            # Also update in sheets dict
            if self.sheets:
                first_sheet = list(self.sheets.keys())[0]
                self.sheets[first_sheet] = df

        logger.info(f"✅ Generated 'url' column for {len(df)} rows")
        return True

    def _fetch_single_audio_duration(self, idx: int, url: str) -> tuple:
        """Helper function to fetch duration for a single audio file."""
        try:
            response = requests.get(url, timeout=30)
            if response.status_code == 200:
                with tempfile.NamedTemporaryFile(suffix='.ogg', delete=False) as tmp:
                    tmp.write(response.content)
                    tmp_path = tmp.name

                try:
                    audio = mutagen.File(tmp_path)
                    if audio is not None and hasattr(audio.info, 'length'):
                        return (idx, round(audio.info.length, 2))
                    return (idx, None)
                finally:
                    os.unlink(tmp_path)
            return (idx, None)
        except Exception:
            return (idx, None)

    def fetch_audio_durations(self, url_column: str = 'url', duration_column: str = 'audio_duration', sheet_name: Optional[str] = None) -> bool:
        """
        Fetch audio files from URLs and extract their durations using multi-threading.
        Uses self.max_workers threads (default: 20).

        Args:
            url_column: Name of column containing audio URLs (default: 'url')
            duration_column: Name of column to store durations (default: 'audio_duration')
            sheet_name: Name of sheet to modify. If None, uses main dataframe.

        Returns:
            True if successful, False otherwise
        """
        if not self.loaded:
            logger.error("No Excel file loaded yet")
            return False

        df = self.get_sheet(sheet_name) if sheet_name else self.df
        if df is None:
            return False

        if url_column not in df.columns:
            logger.error(f"'{url_column}' column not found in the data")
            return False

        urls = df[url_column].tolist()
        durations = self._parallel_process(urls, self._fetch_single_audio_duration, "Fetching audio durations")

        df[duration_column] = durations

        # Update the main dataframe reference
        if sheet_name:
            self.sheets[sheet_name] = df
        else:
            self.df = df
            if self.sheets:
                first_sheet = list(self.sheets.keys())[0]
                self.sheets[first_sheet] = df

        successful = sum(1 for d in durations if d is not None)
        logger.info(f"✅ Fetched durations for {successful}/{len(df)} audio files")
        return True

    def _transcribe_single_audio(self, idx: int, url: str) -> tuple:
        """Transcribe a single audio file using ElevenLabs API with speaker diarization."""
        import time
        max_retries = 3

        for attempt in range(max_retries):
            try:
                # Download audio file
                response = requests.get(url, timeout=120)
                if response.status_code != 200:
                    return (idx, None)

                with tempfile.NamedTemporaryFile(suffix='.ogg', delete=False) as tmp:
                    tmp.write(response.content)
                    tmp_path = tmp.name

                try:
                    # Initialize ElevenLabs client (new instance per call for thread safety)
                    client = ElevenLabs(
                        api_key=os.getenv('ELEVENLABS_API_KEY', 'sk_cbe6399d99abad88d8abab1321a38a25e9e63aab22d1c351')
                    )

                    # Read audio file
                    with open(tmp_path, 'rb') as audio_file:
                        audio_data = audio_file.read()

                    # Transcribe using ElevenLabs with speaker diarization
                    transcript_response = client.speech_to_text.convert(
                        file=audio_data,
                        language_code='hi',  # Hindi
                        num_speakers=2,  # Agent and Customer
                        diarize=True,  # Enable speaker diarization
                        model_id='scribe_v1'
                    )

                    # Format transcript with timestamps and speaker labels
                    formatted_segments = []

                    # ElevenLabs returns 'words' with speaker_id
                    if hasattr(transcript_response, 'words') and transcript_response.words:
                        current_speaker = None
                        current_text = []
                        current_start = 0

                        for word in transcript_response.words:
                            speaker_id = word.speaker_id if hasattr(word, 'speaker_id') else 'Unknown'
                            # Map speaker IDs to friendly names
                            speaker = 'Agent' if speaker_id == 'speaker_0' else 'Customer' if speaker_id == 'speaker_1' else speaker_id

                            if speaker != current_speaker and current_text:
                                # Save previous segment
                                mins, secs = divmod(int(current_start), 60)
                                timestamp = f"{mins}:{secs:02d}"
                                formatted_segments.append(f"[{timestamp}] {current_speaker}: {' '.join(current_text)}")
                                current_text = []

                            if speaker != current_speaker:
                                current_speaker = speaker
                                current_start = word.start if hasattr(word, 'start') else 0

                            word_text = word.text.strip() if hasattr(word, 'text') else ''
                            if word_text:
                                current_text.append(word_text)

                        # Don't forget last segment
                        if current_text:
                            mins, secs = divmod(int(current_start), 60)
                            timestamp = f"{mins}:{secs:02d}"
                            formatted_segments.append(f"[{timestamp}] {current_speaker}: {' '.join(current_text)}")

                    # Fallback to full text if no words
                    elif hasattr(transcript_response, 'text') and transcript_response.text:
                        formatted_segments.append(f"[0:00] {transcript_response.text}")

                    result = "\n".join(formatted_segments)
                    return (idx, result if result else None)

                finally:
                    os.unlink(tmp_path)

            except Exception as e:
                if attempt < max_retries - 1:
                    time.sleep(2 ** attempt)  # Exponential backoff
                    continue
                return (idx, f"Error: {str(e)}")

    def transcribe_calls(self, url_column: str = 'url', status_column: str = 'status', transcript_column: str = 'transcript', sheet_name: Optional[str] = None) -> bool:
        """
        Transcribe successful calls using ElevenLabs API with 20 threads.
        Hindi language with speaker diarization and timestamps.

        Args:
            url_column: Name of column containing audio URLs (default: 'url')
            status_column: Name of column containing call status (default: 'status')
            transcript_column: Name of column to store transcripts (default: 'transcript')
            sheet_name: Name of sheet to modify. If None, uses main dataframe.

        Returns:
            True if successful, False otherwise
        """
        if not self.loaded:
            logger.error("No Excel file loaded yet")
            return False

        df = self.get_sheet(sheet_name) if sheet_name else self.df
        if df is None:
            return False

        if url_column not in df.columns:
            logger.error(f"'{url_column}' column not found")
            return False

        # Filter only successful/completed calls
        successful_mask = df[status_column] == 'completed'
        successful_indices = df[successful_mask].index.tolist()[:10]  # LIMIT: First 10 only
        successful_urls = df.loc[successful_mask, url_column].tolist()[:10]  # LIMIT: First 10 only

        logger.info(f"Found {len(successful_urls)} completed calls to transcribe (LIMITED TO FIRST 10)")

        if len(successful_urls) == 0:
            logger.warning("No completed calls to transcribe")
            return True

        # Initialize transcript column
        if transcript_column not in df.columns:
            df[transcript_column] = None

        # Create index-url pairs for parallel processing
        items = list(zip(successful_indices, successful_urls))

        def process_item(idx: int, item: tuple) -> tuple:
            original_idx, url = item
            _, result = self._transcribe_single_audio(0, url)
            return (idx, (original_idx, result))

        results = self._parallel_process(items, process_item, "Transcribing calls (Hindi)")

        # Update dataframe with results
        for result in results:
            if result is None:
                continue
            original_idx, transcript = result
            if transcript:
                df.at[original_idx, transcript_column] = transcript

        # Update the main dataframe reference
        if sheet_name:
            self.sheets[sheet_name] = df
        else:
            self.df = df
            if self.sheets:
                first_sheet = list(self.sheets.keys())[0]
                self.sheets[first_sheet] = df

        successful = sum(1 for r in results if r is not None and r[1] and not str(r[1]).startswith("Error"))
        logger.info(f"✅ Transcribed {successful}/{len(successful_urls)} calls")
        return True

    def _analyze_single_call(self, idx: int, data: tuple) -> tuple:
        """Analyze a single call transcript using OpenAI."""
        transcript, conversation_script = data

        if not transcript or pd.isna(transcript) or str(transcript).strip() == '':
            return (idx, {
                'call_status': 'Not Connect',
                'call_disposition': 'RnR',
                'bot_score': 0,
                'analysis_notes': 'No transcript available'
            })

        try:
            client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))

            prompt = f"""You are analyzing a phone call transcript from an AI bot conducting Honda customer satisfaction surveys.

## Expected Bot Behavior (Survey Script):
The bot should:
1. Greet: "Hello?" then wait for response
2. Introduce: "Namaste. Main Honda two-wheelers se Priya bol rahi hoon."
3. Confirm name: "Kya meri baat [customer_name] ji se ho rahi hai?"
4. Congratulate: "Aapko nayi Honda [model] kharidne ke liye congratulations"
5. Welcome: "Honda family mein aapka swagat hai"
6. Ask permission: "Hum ek chhota sa survey kar rahe hain... Kya main aapko kuch sawal poochh sakti hoon?"
7. Ask survey questions about: purchase motivation, lifestyle, brand perception, digital behavior, demographics
8. Conclude: "Thank you for your time and valuable feedback"

The bot should handle interruptions politely, acknowledge if asked about being AI, and maintain natural conversation flow.

## Transcript to Analyze:
{transcript}

## Analysis Required:
Analyze this call and provide:

1. **Call Status**:
   - "Connect" = Customer answered and there was some interaction
   - "Not Connect" = No meaningful interaction (just noise, silence, or immediate disconnect)

2. **Call Disposition** (choose ONE):
   - "Completed Call" = Survey was completed or mostly completed
   - "Customer Disconnection" = Customer hung up during the call
   - "Callback" = Customer asked to call back later
   - "RnR" = Ring No Response / No one answered
   - "Switch Off" = Phone was switched off or not reachable

3. **Bot Performance Score (0-10)**:
   - 0-2: Bot failed completely (noise, gibberish, no proper conversation)
   - 3-4: Bot started but couldn't maintain conversation
   - 5-6: Bot had basic conversation but missed key survey elements
   - 7-8: Bot conducted decent survey with minor issues
   - 9-10: Bot performed excellently, natural conversation, completed objectives

4. **Analysis Notes**: Brief explanation of your scoring

Respond in this exact JSON format:
{{
    "call_status": "Connect" or "Not Connect",
    "call_disposition": "Completed Call" or "Customer Disconnection" or "Callback" or "RnR" or "Switch Off",
    "bot_score": <number 0-10>,
    "analysis_notes": "<brief explanation>"
}}"""

            response = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=[{"role": "user", "content": prompt}],
                temperature=0.1,
                response_format={"type": "json_object"}
            )

            result = json.loads(response.choices[0].message.content)
            return (idx, result)

        except Exception as e:
            return (idx, {
                'call_status': 'Not Connect',
                'call_disposition': 'RnR',
                'bot_score': 0,
                'analysis_notes': f'Analysis error: {str(e)}'
            })

    def analyze_calls(self, transcript_column: str = 'transcript', conversation_script: str = None, sheet_name: Optional[str] = None) -> bool:
        """
        Analyze call transcripts using OpenAI to determine call status, disposition, and bot performance.

        Args:
            transcript_column: Name of column containing transcripts (default: 'transcript')
            conversation_script: Optional conversation script JSON string for context
            sheet_name: Name of sheet to modify. If None, uses main dataframe.

        Returns:
            True if successful, False otherwise
        """
        if not self.loaded:
            logger.error("No Excel file loaded yet")
            return False

        df = self.get_sheet(sheet_name) if sheet_name else self.df
        if df is None:
            return False

        if transcript_column not in df.columns:
            logger.error(f"'{transcript_column}' column not found")
            return False

        # Prepare data for parallel processing
        transcripts = df[transcript_column].tolist()
        items = [(t, conversation_script) for t in transcripts]

        logger.info(f"Analyzing {len(items)} call transcripts with OpenAI...")
        results = self._parallel_process(items, self._analyze_single_call, "Analyzing calls with OpenAI")

        # Add new columns
        df['call_status'] = [r['call_status'] if r else 'Not Connect' for r in results]
        df['call_disposition'] = [r['call_disposition'] if r else 'RnR' for r in results]
        df['bot_score'] = [r['bot_score'] if r else 0 for r in results]
        df['analysis_notes'] = [r['analysis_notes'] if r else '' for r in results]

        # Update the main dataframe reference
        if sheet_name:
            self.sheets[sheet_name] = df
        else:
            self.df = df
            if self.sheets:
                first_sheet = list(self.sheets.keys())[0]
                self.sheets[first_sheet] = df

        # Log summary
        connect_count = sum(1 for r in results if r and r['call_status'] == 'Connect')
        avg_score = sum(r['bot_score'] for r in results if r) / len(results) if results else 0

        logger.info(f"✅ Analysis complete:")
        logger.info(f"   - Connected calls: {connect_count}/{len(results)}")
        logger.info(f"   - Average bot score: {avg_score:.1f}/10")

        # Disposition breakdown
        dispositions = {}
        for r in results:
            if r:
                d = r['call_disposition']
                dispositions[d] = dispositions.get(d, 0) + 1
        logger.info(f"   - Dispositions: {dispositions}")

        return True

    def custom_operation_1(self, *args, **kwargs):
        """
        Template for custom operation.
        Add your specific operations here.
        """
        if not self.loaded:
            logger.error("No Excel file loaded yet")
            return False

        # Your operation code here
        logger.info("Executing custom operation 1...")

        # Example: Access data
        # data = self.df

        return True

    def custom_operation_2(self, *args, **kwargs):
        """
        Another template for custom operation.
        """
        if not self.loaded:
            logger.error("No Excel file loaded yet")
            return False

        logger.info("Executing custom operation 2...")
        return True


# ===================================================================
#  Example Usage - Different Ways to Pass File Locations
# ===================================================================
if __name__ == "__main__":
    import sys
    import argparse
    
    # ===================================================================
    #  METHOD 1: Command Line Argument
    # ===================================================================
    # Usage: python report_generator.py /path/to/file.xlsx
    # Usage: python report_generator.py --file /path/to/file.xlsx
    parser = argparse.ArgumentParser(description="Excel Report Generator")
    parser.add_argument(
        "--file", "-f",
        type=str,
        help="Path to Excel file",
        default=None
    )
    parser.add_argument(
        "--sheet", "-s",
        type=str,
        help="Specific sheet name to load (optional)",
        default=None
    )
    parser.add_argument(
        "--output", "-o",
        type=str,
        help="Output file path for saving report",
        default=None
    )
    args = parser.parse_args()
    
    # ===================================================================
    #  METHOD 2: Direct Path in Code
    # ===================================================================
    # Option A: Absolute path
    # excel_file_path = "/Users/hitesh/calls_last10days.xlsv"
    
    # Option B: Relative path from current directory
    # excel_file_path = "data/report.xlsx"
    
    # Option C: Relative path from script location
    # script_dir = Path(__file__).parent
    # excel_file_path = script_dir / "data" / "report.xlsx"
    
    # ===================================================================
    #  METHOD 3: Environment Variable
    # ===================================================================
    # Set: export EXCEL_FILE_PATH="/path/to/file.xlsx"
    # Then use:
    # excel_file_path = os.getenv("EXCEL_FILE_PATH")
    
    # ===================================================================
    #  METHOD 4: User Input (Interactive)
    # ===================================================================
    # excel_file_path = input("Enter Excel file path: ").strip()
    
    # ===================================================================
    #  METHOD 5: Hardcoded Default
    # ===================================================================
    # excel_file_path = "data/report.xlsx"  # Default path
    
    # ===================================================================
    #  Get file path (priority: CLI arg > env var > input > default)
    # ===================================================================
    excel_file_path = (
        args.file or
        os.getenv("EXCEL_FILE_PATH") or
        input("Enter Excel file path (or press Enter for default): ").strip() or
        "data/report.xlsx"  # Default fallback
    )
    
    # ===================================================================
    #  Initialize and Load
    # ===================================================================
    print(f"📂 Loading Excel file: {excel_file_path}")
    
    # Method A: Initialize with path, then load
    generator = ReportGenerator(excel_path=excel_file_path)
    if generator.load_excel(sheet_name=args.sheet):
        # Method B: Initialize empty, then load with path
        # generator = ReportGenerator()
        # generator.load_excel(excel_file_path, sheet_name=args.sheet)
        
        # Get file information
        info = generator.get_info()
        print("\n📊 File Information:")
        print(f"  Path: {info['excel_path']}")
        print(f"  Sheets: {info['sheets']}")
        print(f"  Main sheet shape: {info['main_sheet_shape']}")
        print(f"  Columns: {info['main_sheet_columns']}")
        
        # Preview data
        print("\n📋 Preview (first 5 rows):")
        print(generator.preview(5))
        
        # Perform your operations here
        # generator.custom_operation_1()
        # generator.custom_operation_2()
        
        # Save report if output path provided
        if args.output:
            generator.save_report(args.output)
            print(f"\n✅ Report saved to: {args.output}")
    else:
        print("❌ Failed to load Excel file. Please check the path and try again.")
        sys.exit(1)

