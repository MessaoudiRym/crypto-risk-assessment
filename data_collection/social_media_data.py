import os
import json
import praw
from datetime import datetime, timezone
from config.api_keys import (
    REDDIT_CLIENT_ID,
    REDDIT_CLIENT_SECRET,
    REDDIT_USER_AGENT
)

class SocialMediaDataCollector:
    def __init__(self):
        if not all([REDDIT_CLIENT_ID, REDDIT_CLIENT_SECRET, REDDIT_USER_AGENT]):
            raise ValueError("Les identifiants Reddit ne sont pas correctement configurés.")
        self.reddit = praw.Reddit(
            client_id=REDDIT_CLIENT_ID,
            client_secret=REDDIT_CLIENT_SECRET,
            user_agent=REDDIT_USER_AGENT
        )

    def collect_reddit_posts(self, subreddit_name="cryptocurrency", sort="hot", limit=100, pages=1):
        """Récupère les posts Reddit sur plusieurs pages"""
        try:
            subreddit = self.reddit.subreddit(subreddit_name)
            posts_data = []

            for _ in range(pages):
                posts = list(getattr(subreddit, sort)(limit=limit))
                for post in posts:
                    author_name = post.author.name if post.author else "Unknown"
                    posts_data.append({
                        "id": post.id,
                        "title": post.title,
                        "text": post.selftext or "",
                        "author": author_name,
                        "score": post.score,
                        "num_comments": post.num_comments,
                        "created_utc": datetime.fromtimestamp(post.created_utc, tz=timezone.utc)
                                            .strftime('%Y-%m-%d %H:%M:%S UTC'),
                        "subreddit": subreddit_name
                    })
            return posts_data

        except Exception as e:
            print(f"Erreur lors de la récupération des posts Reddit: {e}")
            return []

    def get_comments_for_posts(self, posts, max_comments=10):
        """Récupère les commentaires de chaque post Reddit"""
        comments_data = []

        for post in posts:
            try:
                submission = self.reddit.submission(id=post["id"])
                submission.comments.replace_more(limit=0)

                post_comments = []
                for comment in submission.comments[:max_comments]:
                    post_comments.append({
                        "comment_id": comment.id,
                        "author": comment.author.name if comment.author else "Unknown",
                        "text": comment.body,
                        "score": comment.score,
                        "created_utc": datetime.fromtimestamp(comment.created_utc, tz=timezone.utc)
                                            .strftime('%Y-%m-%d %H:%M:%S UTC')
                    })

                comments_data.append({
                    "post_id": post["id"],
                    "comments": post_comments
                })

            except Exception as e:
                print(f"Erreur pour les commentaires du post '{post['id']}': {e}")

        return comments_data

def fetch_social_media_data(
    subreddit: str = "cryptocurrency",
    sort: str = "hot",
    limit: int = 100,
    pages: int = 5,
    max_comments: int = 10,
    output_dir: str = "data/collected"
) -> None:
    collector = SocialMediaDataCollector()

    posts = collector.collect_reddit_posts(
        subreddit_name=subreddit,
        sort=sort,
        limit=limit,
        pages=pages
    )

    comments = collector.get_comments_for_posts(posts, max_comments=max_comments)

    comments_map = {c["post_id"]: c["comments"] for c in comments}
    for post in posts:
        post["comments"] = comments_map.get(post["id"], [])

    os.makedirs(output_dir, exist_ok=True)
    safe_sub = subreddit.replace(" ", "_").lower()
    output_path = os.path.join(output_dir, f"social_media_data_{safe_sub}.json")

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(posts, f, ensure_ascii=False, indent=2)
