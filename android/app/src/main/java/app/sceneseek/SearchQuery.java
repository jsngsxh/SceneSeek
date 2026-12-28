package app.sceneseek;

final class SearchQuery {
    private SearchQuery() {}

    static String normalize(String query) {
        String cleaned = query.trim()
                .replaceFirst("^(?:请\\s*)?(?:给我|帮我)?(?:找一下|找出来|找出|查找|寻找|搜索|找)\\s*", "")
                .replaceFirst("[，,]\\s*(?:每次|分别|都单独).*$", "")
                .replaceFirst("[。！!？?]+$", "")
                .replaceFirst("(?:的)?(?:片段|镜头|过程)$", "")
                .trim();
        return cleaned.isEmpty() ? query : cleaned;
    }
}
