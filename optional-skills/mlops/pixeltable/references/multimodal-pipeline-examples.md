# Multimodal Pipeline Examples

Copy-paste notebook recipes. Run each via `terminal` with Python 3.11 or newer. For an `app.py` plus `pxt schema` / `pxt service`, use `references/apps-and-cloud.md`.

Shared rules:

- Pass `if_exists='ignore'` on `create_*` and `add_*`. It does not update an expression that already exists. Change one with `alter_computed_column`.
- `rag.docs` and `video.raw` use the same columns as the matching recipes in `SKILL.md`. `if_exists='ignore'` does not add a missing column.
- Call `.where()` once. Combine predicates with `&` and `|`.
- `similarity` takes `string=`, `image=`, `audio=`, `video=`, `document=`, or `vector=`.
- Extra provider fields go in `model_kwargs={}`. Anthropic `messages` still needs top-level `max_tokens=`. Whisper `language` is a `model_kwargs` entry, not a top-level argument.
- Provider calls retry on their own (10 times for OpenAI, Anthropic, and Gemini rate limits; 3 times otherwise). Do not wrap them in another retry loop.
- `frame_iterator` columns are `frame` and `frame_attrs`. Pass the image column itself as `image_url`. Pixeltable serializes it. A public URL string, such as the column's `fileurl`, also works.
- `document_splitter(..., separators='token_limit')` needs `tiktoken`. `separators='sentence'` needs spaCy.

## 1. Document RAG with Semantic Search

Index PDFs and search by meaning.

```python
import pixeltable as pxt
from pixeltable.functions.document import document_splitter
from pixeltable.functions.huggingface import sentence_transformer

pxt.create_dir('rag', if_exists='ignore')

# Store documents
docs = pxt.create_table('rag.docs', {
    'doc': pxt.Document,
    'source': pxt.String
}, if_exists='ignore')

# Split into chunks
chunks = pxt.create_view(
    'rag.chunks', docs,
    iterator=document_splitter(docs.doc, separators='token_limit', limit=300),
    if_exists='ignore'
)

# Add embedding index for similarity search
embed_fn = sentence_transformer.using(model_id='intfloat/e5-large-v2')
chunks.add_embedding_index('text', embedding=embed_fn, if_exists='ignore')

# Insert documents
docs.insert([
    {'doc': '/path/to/paper.pdf', 'source': 'arxiv'},
    {'doc': '/path/to/report.pdf', 'source': 'internal'}
])

# Search
sim = chunks.text.similarity(string='What are the key findings?')
results = chunks.order_by(sim, asc=False).limit(5).select(
    chunks.text, sim, docs.source
).collect()
print(results)
```

## 2. Video Frame Analysis with LLM Captions

Extract frames from video and caption each with GPT-4.

```python
import pixeltable as pxt
from pixeltable.functions.video import frame_iterator
from pixeltable.functions.openai import chat_completions

pxt.create_dir('video', if_exists='ignore')

# Store videos
videos = pxt.create_table('video.raw', {
    'video': pxt.Video,
    'title': pxt.String
}, if_exists='ignore')

# Extract frames at 1 fps
frames = pxt.create_view(
    'video.frames', videos,
    iterator=frame_iterator(videos.video, fps=1.0),
    if_exists='ignore'
)

# Auto-caption every frame. image_url is the image column; Pixeltable serializes it.
frames.add_computed_column(
    caption=chat_completions(
        messages=[{'role': 'user', 'content': [
            {'type': 'image_url', 'image_url': frames.frame},
            {'type': 'text', 'text': 'Describe this frame in one sentence.'}
        ]}],
        model='gpt-4.1-mini'
    ).choices[0].message.content,
    if_exists='ignore'
)

# Insert a video -- frames are extracted and captioned automatically
videos.insert([{'video': '/path/to/video.mp4', 'title': 'Demo'}])

# Query captioned frames
print(frames.select(frames.frame, frames.caption).limit(10).collect())
```

## 3. Image Similarity Search with CLIP

Cross-modal search: find images using text queries.

```python
import pixeltable as pxt
from pixeltable.functions.huggingface import clip

pxt.create_dir('images', if_exists='ignore')

# Store images with metadata
imgs = pxt.create_table('images.gallery', {
    'image': pxt.Image,
    'tags': pxt.String
}, if_exists='ignore')

# Add CLIP embedding index for cross-modal search
embed_fn = clip.using(model_id='openai/clip-vit-base-patch32')
imgs.add_embedding_index('image', embedding=embed_fn, if_exists='ignore')

# Insert images
imgs.insert([
    {'image': '/path/to/sunset.jpg', 'tags': 'nature'},
    {'image': '/path/to/city.jpg', 'tags': 'urban'}
])

# Search images with a text query
sim = imgs.image.similarity(string='a sunset over the ocean')
results = imgs.order_by(sim, asc=False).limit(5).select(
    imgs.image, imgs.tags, sim
).collect()
print(results)
```

## 4. Audio Transcription Pipeline

Transcribe audio files and search transcripts.

```python
import pixeltable as pxt
from pixeltable.functions.openai import transcriptions

pxt.create_dir('audio', if_exists='ignore')

recordings = pxt.create_table('audio.recordings', {
    'audio': pxt.Audio,
    'speaker': pxt.String
}, if_exists='ignore')

# Auto-transcribe every audio file. language belongs in model_kwargs, not as its own argument.
recordings.add_computed_column(
    transcript=transcriptions(
        audio=recordings.audio, model='whisper-1', model_kwargs={'language': 'en'}
    ).text,
    if_exists='ignore'
)

recordings.insert([{'audio': '/path/to/meeting.mp3', 'speaker': 'Alice'}])

# Query transcripts
print(recordings.select(
    recordings.speaker, recordings.transcript
).collect())
```

## 5. Chained AI Pipeline (Multi-Step)

Combine multiple AI operations in a single table.

```python
import pixeltable as pxt
from pixeltable.functions.openai import chat_completions
from pixeltable.functions.huggingface import sentence_transformer

pxt.create_dir('pipeline', if_exists='ignore')

articles = pxt.create_table('pipeline.articles', {
    'title': pxt.String,
    'body': pxt.String
}, if_exists='ignore')

# Step 1: Auto-summarize on insert
articles.add_computed_column(
    summary=chat_completions(
        messages=[{
            'role': 'user',
            'content': pxt.functions.string.format(
                'Summarize in 2 sentences:\n\n{body}', body=articles.body
            )
        }],
        model='gpt-4.1-mini'
    ).choices[0].message.content,
    if_exists='ignore'
)

# Step 2: Embed the summary for search
embed_fn = sentence_transformer.using(model_id='all-MiniLM-L6-v2')
articles.add_embedding_index('summary', embedding=embed_fn, if_exists='ignore')

# Insert triggers both summarization and embedding
articles.insert([{
    'title': 'Attention Is All You Need',
    'body': 'We propose a new simple network architecture...'
}])

# Semantic search over summaries
sim = articles.summary.similarity(string='transformer architecture for NLP')
results = articles.order_by(sim, asc=False).limit(5).select(
    articles.title, articles.summary, sim
).collect()
print(results)
```
