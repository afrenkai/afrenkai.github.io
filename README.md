# Personal-Site-Real

## Local 

```bash
./build.sh serve --root=. --host=127.0.0.1 --port=whatever
```

test:

```bash
./build.sh test
```

## Blog posts

Copy [the Markdown post template](templates/blog-post.md) into `content/blogs/`. Set `date` to a `YYYY-MM-DD` value such as `2026-12-07`, or leave it blank for an undated post. To date an existing post, add the `---` block above its current content.

Run `./build.sh blogs` to rebuild the posts and index. Dated posts appear newest first, followed by undated posts.

## Projects

Put each mini page in `projects/<name>/index.html`. Copy the project section in [the Projects index](projects/index.html), then update the heading link, the iframe `src` and `title`, and the GitHub repository link and its accessible label. Adjust the iframe `height` to fit your preview.

For an illustrated preview, copy an existing mini page and replace its `preview.jpg` and image description.

## Prod
Run build and server:

```bash
./build.sh release
zig-out/bin/site-server --root=. --host=127.0.0.1 --port=whatever
```
