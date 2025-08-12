#!/usr/bin/env python3

import argparse
import subprocess
import sys
import json
import requests
from pathlib import Path
from typing import Optional, Dict, Any


class GitCodeReviewer:
    def __init__(self, api_url: str, api_key: str, model: str = "/app/models/gobs3-13B", prompt_file: str = "review_prompt.txt"):
        self.api_url = api_url
        self.api_key = api_key
        self.model = model
        self.prompt_file = prompt_file
        
    def get_git_diff(self, commit1: str, commit2: str = None) -> str:
        """Get git diff between two commits or from commit1 to HEAD"""
        try:
            if commit2:
                cmd = ["git", "diff", commit1, commit2]
            else:
                cmd = ["git", "diff", commit1]
            
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                check=True
            )
            return result.stdout
        except subprocess.CalledProcessError as e:
            raise Exception(f"Git diff failed: {e.stderr}")
    
    def load_system_prompt(self) -> str:
        """Load system prompt from file"""
        try:
            with open(self.prompt_file, 'r') as f:
                return f.read().strip()
        except FileNotFoundError:
            raise Exception(f"Prompt file '{self.prompt_file}' not found")
    
    def call_llm(self, system_prompt: str, user_content: str) -> str:
        """Call VLLM API for code review"""
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content}
            ],
            "max_tokens": 2000,
            "temperature": 0.3,
            "stream": False
        }
        
        try:
            response = requests.post(
                f"{self.api_url}/v1/chat/completions",
                headers=headers,
                json=payload,
                timeout=120
            )
            response.raise_for_status()
            
            result = response.json()
            return result["choices"][0]["message"]["content"]
        except requests.RequestException as e:
            raise Exception(f"VLLM API call failed: {e}")
    
    def validate_commits(self, commit1: str, commit2: str = None) -> None:
        """Validate that commits exist"""
        commits = [commit1]
        if commit2:
            commits.append(commit2)
            
        for commit in commits:
            try:
                subprocess.run(
                    ["git", "rev-parse", "--verify", commit],
                    capture_output=True,
                    check=True
                )
            except subprocess.CalledProcessError:
                raise Exception(f"Invalid commit ID: {commit}")
    
    def review_code(self, commit1: str, commit2: str = None) -> str:
        """Main method to perform code review"""
        self.validate_commits(commit1, commit2)
        
        git_diff = self.get_git_diff(commit1, commit2)
        if not git_diff.strip():
            if commit2:
                return "No differences found between the specified commits."
            else:
                return "No differences found between the commit and current HEAD."
        
        system_prompt = self.load_system_prompt()
        
        diff_description = f"from {commit1} to {commit2}" if commit2 else f"from {commit1} to HEAD"
        user_prompt = f"""Please review the following git diff {diff_description} and provide feedback:

```diff
{git_diff}
```

Please provide:
1. Overall assessment of the changes
2. Potential issues or bugs
3. Code quality suggestions  
4. Security considerations
5. Performance implications
"""
        
        return self.call_llm(system_prompt, user_prompt)


def main():
    parser = argparse.ArgumentParser(description="Git diff code reviewer using VLLM LLM")
    parser.add_argument("commit1", help="First commit ID (mandatory)")
    parser.add_argument("commit2", nargs="?", help="Second commit ID (optional, defaults to HEAD if not provided)")
    parser.add_argument("--api-url", required=True, help="VLLM API endpoint URL")
    parser.add_argument("--api-key", required=True, help="API key for VLLM service")
    parser.add_argument("--model", default="/app/models/gobs3-13B", help="VLLM model name (default: /app/models/gobs3-13B)")
    parser.add_argument("--prompt-file", default="review_prompt.txt", 
                       help="File containing system prompt (default: review_prompt.txt)")
    parser.add_argument("--output", help="Output file (optional, prints to stdout if not specified)")
    
    args = parser.parse_args()
    
    try:
        reviewer = GitCodeReviewer(args.api_url, args.api_key, args.model, args.prompt_file)
        review_result = reviewer.review_code(args.commit1, args.commit2)
        
        if args.output:
            with open(args.output, 'w') as f:
                f.write(review_result)
            print(f"Code review saved to: {args.output}")
        else:
            print("=" * 50)
            print("CODE REVIEW RESULTS")
            print("=" * 50)
            print(review_result)
            
    except Exception as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()