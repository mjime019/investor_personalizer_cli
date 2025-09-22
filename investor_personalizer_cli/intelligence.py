"""
Advanced Intelligence Engine for Investor Personalizer CLI

This module provides intelligent content analysis, filtering, and relevance scoring
for press releases, deal pages, and other investment-related content.
"""

import re
import json
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
from datetime import datetime, timedelta
import httpx
from bs4 import BeautifulSoup
from .config import Settings


@dataclass
class ContentAnalysis:
    """Results of content analysis for a piece of content."""
    url: str
    title: str
    content_type: str  # 'press_release', 'deal_announcement', 'news_article', 'portfolio_page', 'other'
    relevance_score: float  # 0.0 to 1.0
    deal_keywords: List[str]
    investment_mentions: List[str]
    company_mentions: List[str]
    date_mentioned: Optional[str]
    deal_size: Optional[str]
    deal_type: Optional[str]  # 'acquisition', 'investment', 'joint_venture', 'partnership', 'other'
    confidence: float  # 0.0 to 1.0
    summary: str


@dataclass
class SearchResult:
    """Enhanced search result with intelligence analysis."""
    url: str
    title: str
    snippet: str
    source: str
    analysis: Optional[ContentAnalysis] = None
    raw_score: float = 0.0
    final_score: float = 0.0


class ContentAnalyzer:
    """Analyzes content to extract investment-related information."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.deal_keywords = {
            'acquisition': ['acquired', 'acquisition', 'buyout', 'purchase', 'merger', 'consolidation'],
            'investment': ['investment', 'funding', 'capital', 'equity', 'debt', 'round', 'series'],
            'joint_venture': ['joint venture', 'partnership', 'collaboration', 'alliance', 'strategic partnership'],
            'portfolio': ['portfolio', 'portfolio company', 'investee', 'backed by', 'funded by'],
            'exit': ['exit', 'ipo', 'public offering', 'sale', 'divestiture', 'liquidation']
        }
        
        self.investment_terms = [
            'million', 'billion', 'valuation', 'valuation', 'pre-money', 'post-money',
            'lead investor', 'co-investor', 'syndicate', 'term sheet', 'due diligence',
            'growth capital', 'venture capital', 'private equity', 'mezzanine', 'bridge'
        ]
        
        self.company_indicators = [
            'inc', 'corp', 'corporation', 'llc', 'ltd', 'limited', 'company', 'group',
            'holdings', 'partners', 'capital', 'ventures', 'fund', 'management'
        ]

    def analyze_content(self, url: str, title: str, content: str) -> ContentAnalysis:
        """Analyze content and extract investment-related information."""
        content_lower = content.lower()
        title_lower = title.lower()
        
        # Determine content type
        content_type = self._classify_content_type(title_lower, content_lower)
        
        # Extract deal keywords
        deal_keywords = self._extract_deal_keywords(content_lower)
        
        # Extract investment mentions
        investment_mentions = self._extract_investment_mentions(content_lower)
        
        # Extract company mentions
        company_mentions = self._extract_company_mentions(content_lower)
        
        # Extract date
        date_mentioned = self._extract_date(content_lower)
        
        # Extract deal size
        deal_size = self._extract_deal_size(content_lower)
        
        # Determine deal type
        deal_type = self._determine_deal_type(deal_keywords, content_lower)
        
        # Calculate relevance score
        relevance_score = self._calculate_relevance_score(
            content_type, deal_keywords, investment_mentions, deal_type
        )
        
        # Calculate confidence
        confidence = self._calculate_confidence(
            deal_keywords, investment_mentions, deal_size, date_mentioned
        )
        
        # Generate summary
        summary = self._generate_summary(title, content, deal_type, deal_size)
        
        return ContentAnalysis(
            url=url,
            title=title,
            content_type=content_type,
            relevance_score=relevance_score,
            deal_keywords=deal_keywords,
            investment_mentions=investment_mentions,
            company_mentions=company_mentions,
            date_mentioned=date_mentioned,
            deal_size=deal_size,
            deal_type=deal_type,
            confidence=confidence,
            summary=summary
        )

    def _classify_content_type(self, title: str, content: str) -> str:
        """Classify the type of content."""
        press_indicators = ['press release', 'announcement', 'news release', 'media release']
        deal_indicators = ['acquisition', 'investment', 'funding', 'partnership', 'joint venture']
        portfolio_indicators = ['portfolio', 'portfolio company', 'investee']
        
        if any(indicator in title for indicator in press_indicators):
            return 'press_release'
        elif any(indicator in title or indicator in content for indicator in deal_indicators):
            return 'deal_announcement'
        elif any(indicator in title or indicator in content for indicator in portfolio_indicators):
            return 'portfolio_page'
        elif 'news' in title or 'article' in title:
            return 'news_article'
        else:
            return 'other'

    def _extract_deal_keywords(self, content: str) -> List[str]:
        """Extract deal-related keywords from content."""
        found_keywords = []
        for category, keywords in self.deal_keywords.items():
            for keyword in keywords:
                if keyword in content:
                    found_keywords.append(keyword)
        return list(set(found_keywords))

    def _extract_investment_mentions(self, content: str) -> List[str]:
        """Extract investment-related terms from content."""
        found_terms = []
        for term in self.investment_terms:
            if term in content:
                found_terms.append(term)
        return list(set(found_terms))

    def _extract_company_mentions(self, content: str) -> List[str]:
        """Extract company mentions from content."""
        # Simple pattern matching for company names
        company_pattern = r'\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*(?:\s+(?:' + '|'.join(self.company_indicators) + r'))?\b'
        matches = re.findall(company_pattern, content)
        return list(set(matches))

    def _extract_date(self, content: str) -> Optional[str]:
        """Extract date mentions from content."""
        # Look for common date patterns
        date_patterns = [
            r'\b(?:january|february|march|april|may|june|july|august|september|october|november|december)\s+\d{1,2},?\s+\d{4}\b',
            r'\b\d{1,2}/\d{1,2}/\d{4}\b',
            r'\b\d{4}-\d{2}-\d{2}\b'
        ]
        
        for pattern in date_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            if matches:
                return matches[0]
        return None

    def _extract_deal_size(self, content: str) -> Optional[str]:
        """Extract deal size information from content."""
        # Look for monetary amounts
        money_patterns = [
            r'\$[\d,]+(?:\.\d+)?\s*(?:million|billion|m|b)\b',
            r'\b[\d,]+(?:\.\d+)?\s*(?:million|billion|m|b)\s*(?:dollars?|usd)?\b'
        ]
        
        for pattern in money_patterns:
            matches = re.findall(pattern, content, re.IGNORECASE)
            if matches:
                return matches[0]
        return None

    def _determine_deal_type(self, deal_keywords: List[str], content: str) -> Optional[str]:
        """Determine the type of deal based on keywords and content."""
        if any(kw in deal_keywords for kw in self.deal_keywords['acquisition']):
            return 'acquisition'
        elif any(kw in deal_keywords for kw in self.deal_keywords['investment']):
            return 'investment'
        elif any(kw in deal_keywords for kw in self.deal_keywords['joint_venture']):
            return 'joint_venture'
        elif any(kw in deal_keywords for kw in self.deal_keywords['portfolio']):
            return 'portfolio'
        elif any(kw in deal_keywords for kw in self.deal_keywords['exit']):
            return 'exit'
        else:
            return 'other'

    def _calculate_relevance_score(self, content_type: str, deal_keywords: List[str], 
                                 investment_mentions: List[str], deal_type: Optional[str]) -> float:
        """Calculate relevance score (0.0 to 1.0)."""
        score = 0.0
        
        # Base score by content type
        type_scores = {
            'press_release': 0.8,
            'deal_announcement': 0.9,
            'portfolio_page': 0.7,
            'news_article': 0.6,
            'other': 0.3
        }
        score += type_scores.get(content_type, 0.3)
        
        # Boost for deal keywords
        score += min(len(deal_keywords) * 0.1, 0.3)
        
        # Boost for investment mentions
        score += min(len(investment_mentions) * 0.05, 0.2)
        
        # Boost for specific deal types
        if deal_type in ['acquisition', 'investment', 'joint_venture']:
            score += 0.1
        
        return min(score, 1.0)

    def _calculate_confidence(self, deal_keywords: List[str], investment_mentions: List[str],
                            deal_size: Optional[str], date_mentioned: Optional[str]) -> float:
        """Calculate confidence score (0.0 to 1.0)."""
        confidence = 0.0
        
        # Base confidence
        confidence += 0.3
        
        # Boost for deal keywords
        confidence += min(len(deal_keywords) * 0.1, 0.3)
        
        # Boost for investment terms
        confidence += min(len(investment_mentions) * 0.05, 0.2)
        
        # Boost for deal size
        if deal_size:
            confidence += 0.1
        
        # Boost for date
        if date_mentioned:
            confidence += 0.1
        
        return min(confidence, 1.0)

    def _generate_summary(self, title: str, content: str, deal_type: Optional[str], 
                         deal_size: Optional[str]) -> str:
        """Generate a summary of the content."""
        summary_parts = []
        
        if deal_type:
            summary_parts.append(f"Deal type: {deal_type}")
        
        if deal_size:
            summary_parts.append(f"Deal size: {deal_size}")
        
        # Add first sentence of content as context
        sentences = content.split('.')
        if sentences:
            summary_parts.append(f"Context: {sentences[0].strip()}.")
        
        return " | ".join(summary_parts)


class SmartFilter:
    """Intelligent filtering and scoring of search results."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.analyzer = ContentAnalyzer(settings)
        
        # Domain scoring weights
        self.domain_weights = {
            'press_releases': 1.0,
            'news': 0.8,
            'blogs': 0.6,
            'social': 0.4,
            'other': 0.5
        }
        
        # Recency scoring (days)
        self.recency_weights = {
            0: 1.0,    # Today
            7: 0.9,    # This week
            30: 0.7,   # This month
            90: 0.5,   # This quarter
            365: 0.3   # This year
        }

    def filter_and_score_results(self, results: List[Dict[str, Any]], 
                               firm_name: str, website: str) -> List[SearchResult]:
        """Filter and score search results intelligently."""
        enhanced_results = []
        
        for result in results:
            # Create SearchResult object
            search_result = SearchResult(
                url=result.get('url', ''),
                title=result.get('title', ''),
                snippet=result.get('snippet', ''),
                source=result.get('source', ''),
                raw_score=result.get('score', 0.0)
            )
            
            # Calculate domain score
            domain_score = self._calculate_domain_score(search_result.url)
            
            # Calculate recency score
            recency_score = self._calculate_recency_score(search_result.url, search_result.title)
            
            # Calculate firm relevance score
            firm_score = self._calculate_firm_relevance(search_result, firm_name, website)
            
            # Combine scores
            final_score = (
                domain_score * 0.3 +
                recency_score * 0.2 +
                firm_score * 0.3 +
                search_result.raw_score * 0.2
            )
            
            search_result.final_score = final_score
            enhanced_results.append(search_result)
        
        # Sort by final score
        enhanced_results.sort(key=lambda x: x.final_score, reverse=True)
        
        return enhanced_results

    def _calculate_domain_score(self, url: str) -> float:
        """Calculate score based on domain type."""
        domain = url.lower()
        
        if any(indicator in domain for indicator in ['prnewswire', 'businesswire', 'globenewswire']):
            return self.domain_weights['press_releases']
        elif any(indicator in domain for indicator in ['reuters', 'bloomberg', 'wsj', 'ft.com']):
            return self.domain_weights['news']
        elif any(indicator in domain for indicator in ['blog', 'medium', 'substack']):
            return self.domain_weights['blogs']
        elif any(indicator in domain for indicator in ['twitter', 'linkedin', 'facebook']):
            return self.domain_weights['social']
        else:
            return self.domain_weights['other']

    def _calculate_recency_score(self, url: str, title: str) -> float:
        """Calculate score based on content recency."""
        # For now, return a default score
        # In a full implementation, you'd parse dates from content or metadata
        return 0.7

    def _calculate_firm_relevance(self, result: SearchResult, firm_name: str, website: str) -> float:
        """Calculate relevance to the specific firm."""
        score = 0.0
        content = f"{result.title} {result.snippet}".lower()
        firm_lower = firm_name.lower()
        
        # Direct firm name mention
        if firm_lower in content:
            score += 0.5
        
        # Website domain mention
        if website:
            domain = website.replace('https://', '').replace('http://', '').replace('www.', '')
            if domain in content:
                score += 0.3
        
        # Partial firm name match
        firm_words = firm_lower.split()
        for word in firm_words:
            if len(word) > 3 and word in content:
                score += 0.1
        
        return min(score, 1.0)


class AutoFallback:
    """Automatic fallback between search modes based on result quality."""
    
    def __init__(self, settings: Settings):
        self.settings = settings
        self.filter = SmartFilter(settings)
        
        # Quality thresholds
        self.min_results_threshold = 3
        self.min_avg_score_threshold = 0.5
        self.min_high_quality_results = 1

    def should_fallback(self, results: List[SearchResult], current_mode: str) -> Tuple[bool, str]:
        """Determine if we should fallback to another search mode."""
        if not results:
            return True, self._get_next_mode(current_mode)
        
        # Check if we have enough results
        if len(results) < self.min_results_threshold:
            return True, self._get_next_mode(current_mode)
        
        # Check average score
        avg_score = sum(r.final_score for r in results) / len(results)
        if avg_score < self.min_avg_score_threshold:
            return True, self._get_next_mode(current_mode)
        
        # Check for high-quality results
        high_quality = [r for r in results if r.final_score > 0.7]
        if len(high_quality) < self.min_high_quality_results:
            return True, self._get_next_mode(current_mode)
        
        return False, current_mode

    def _get_next_mode(self, current_mode: str) -> str:
        """Get the next search mode to try."""
        fallback_chain = ['SERPAPI', 'APIFY_SERP', 'APIFY_CRAWL', 'SITE_ONLY']
        
        try:
            current_index = fallback_chain.index(current_mode)
            if current_index < len(fallback_chain) - 1:
                return fallback_chain[current_index + 1]
        except ValueError:
            pass
        
        return 'SITE_ONLY'  # Final fallback


def analyze_url_content(url: str, settings: Settings) -> Optional[ContentAnalysis]:
    """Analyze content from a URL."""
    try:
        with httpx.Client(timeout=settings.http_timeout_secs) as client:
            response = client.get(url, headers={'User-Agent': 'Mozilla/5.0'})
            response.raise_for_status()
            
            soup = BeautifulSoup(response.text, 'html.parser')
            
            # Extract title
            title = soup.find('title')
            title_text = title.get_text().strip() if title else ''
            
            # Extract main content
            content_selectors = [
                'article', 'main', '.content', '.post-content', 
                '.article-content', '.entry-content', 'p'
            ]
            
            content_text = ''
            for selector in content_selectors:
                elements = soup.select(selector)
                if elements:
                    content_text = ' '.join([elem.get_text().strip() for elem in elements])
                    break
            
            if not content_text:
                content_text = soup.get_text()
            
            # Clean up content
            content_text = ' '.join(content_text.split())
            
            # Analyze content
            analyzer = ContentAnalyzer(settings)
            return analyzer.analyze_content(url, title_text, content_text)
            
    except Exception as e:
        print(f"Error analyzing {url}: {e}")
        return None
