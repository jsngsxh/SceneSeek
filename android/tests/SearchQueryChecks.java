package app.sceneseek;

public final class SearchQueryChecks {
    public static void main(String[] args) {
        expect("寻找老师讲课的片段", "老师讲课");
        expect("帮我找拿杯子但没喝水的片段", "拿杯子但没喝水");
        expect("找出每次进球的镜头，分别输出", "每次进球");
        expect("找", "找");
        System.out.println("Search query normalization checks passed.");
    }

    private static void expect(String query, String expected) {
        if (!expected.equals(SearchQuery.normalize(query))) {
            throw new AssertionError(query);
        }
    }
}
